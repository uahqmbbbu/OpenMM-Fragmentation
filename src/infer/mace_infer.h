#pragma once
#ifndef INFERENCER_MACE_H_
#define INFERENCER_MACE_H_

// scripted MACE 基础模型. 前向与旧 client 一致, 只是不再从 socket 收坐标:
//   输入 dict: ptr, batch, positions, cell, node_attrs,
//              edge_index, shifts, unit_shifts
//   输出 dict: energy (eV), forces (eV/Å, 形状 [原子, 3])
// 服务把 positions 从 nm 换成 Å, 再把结果换回 kJ/mol 与 kJ/mol/nm.
// 原子序数到 one-hot 的表来自模型属性 atomic_numbers, 截断来自 r_max (Å).
//
// 结构组成 (ptr, z) 在模拟全程不变, 每步只有坐标变. 所以 Prepare 按
// batch_size 把输入切成 chunk, 每块的不变量在 device 上只建一次
// (mace_prepare.h), 之后每步 Forward 只接受组成相同的 input, 只覆盖坐标,
// 边列表按坐标重算 (mace_forward.h).

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>

#include <torch/script.h>

#include "infer/infer.h"

// 一个前向 chunk 的不变量与复用缓冲. 由 MaceInferencer::Prepare 建立,
// 之后每步 Forward 复用. 本文件只被 mace.h 包含, 依赖 mace.h 已包含的头.
//
// 边缓冲首次前向时按实际边数分配, 之后不够才扩容; shifts / unit_shifts
// 恒零, 只在分配时清零一次.
struct MaceChunk {
    std::int64_t atom_begin{0}; // 在 MaceInput 里的起始原子
    std::int64_t atoms{0};
    std::int64_t edge_cap{0};

    torch::Tensor pinned_pos; // CPU (pinned) f64 [atoms, 3]
    torch::Tensor positions;  // device, 推理 dtype, [atoms, 3]
    torch::Tensor cell;       // device, [chunk 结构数, 3, 3]
    torch::Tensor ptr;        // device, i64
    torch::Tensor batch;      // device, i64
    torch::Tensor node_attrs; // device, one-hot
    torch::Tensor sys_mask;   // device, bool [atoms, atoms]: 同体系且非对角
    torch::Tensor eye3;       // device, 3x3 单位阵, 算 cell 用

    torch::Tensor edge_index;  // device, i64 [2, edge_cap]
    torch::Tensor shifts;      // device, [edge_cap, 3]
    torch::Tensor unit_shifts; // device, [edge_cap, 3]
};

class MaceInferencer : public Inferencer {
  public:
    MaceInferencer(const std::string &model_path,
                   const std::string &device_name, const std::string &precision,
                   int batch_size);
    MaceInferencer(const MaceInferencer &) = delete;
    auto operator=(const MaceInferencer &) -> MaceInferencer & = delete;

    auto Prepare(const ModelInput &input) -> void override;

    [[nodiscard]] auto Forward(const ModelInput &input) -> ModelOutput override;

  private:
    auto CheckInput(const ModelInput &input) const -> void;
    
    [[nodiscard]] auto BuildChunk(const ModelInput &input, std::int64_t begin,
                                  std::int64_t end) -> MaceChunk;
    auto RunChunk(MaceChunk &chunk, const ModelInput &input, ModelOutput &out)
        -> void;

    torch::jit::script::Module model;
    torch::Device device;
    torch::ScalarType dtype{torch::kFloat32};
    int batch_size{1};
    torch::Tensor r_max_sq; // device 标量, 推理 dtype
    std::int64_t num_classes{0};
    std::vector<std::int64_t> z_map; // 原子序数 -> 模型类别, 缺的为 -1
    torch::Tensor z_map_device;

    std::vector<MaceChunk> chunks;
    std::vector<std::int64_t> ptr_cache;
    std::vector<int> z_cache;
    bool prepared{false};
};

inline MaceInferencer::MaceInferencer(const std::string &model_path,
                                      const std::string &device_name,
                                      const std::string &precision,
                                      int batch_size_in)
    : device(device_name), batch_size(batch_size_in) {
    if (model_path.empty()) {
        throw std::runtime_error("MaceInferencer: model path is empty");
    }
    if (batch_size < 1) {
        throw std::runtime_error("MaceInferencer: batch must be >= 1");
    }

    std::string key = precision;
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (key == "fp32" || key == "float32") {
        dtype = torch::kFloat32;
    } else if (key == "fp64" || key == "float64") {
        dtype = torch::kFloat64;
    } else {
        throw std::runtime_error(
            "MaceInferencer: precision must be fp32 or fp64, got " + precision);
    }

    try {
        model = torch::jit::load(model_path);
    } catch (const c10::Error &err) {
        throw std::runtime_error("MaceInferencer: failed to load " +
                                 model_path + " (" + err.what() + ")");
    }
    model.to(device, dtype);
    model.eval();

    c10::IValue r_attr;
    c10::IValue z_attr;
    try {
        r_attr = model.attr("r_max");
        z_attr = model.attr("atomic_numbers");
    } catch (const c10::Error &err) {
        throw std::runtime_error(
            std::string("MaceInferencer: model has no r_max/atomic_numbers "
                        "(expected a scripted MACE model): ") +
            err.what());
    }

    if (r_attr.isTensor()) {
        const auto t = r_attr.toTensor();
        if (t.numel() != 1) {
            throw std::runtime_error("MaceInferencer: r_max must be a scalar");
        }
        r_max = t.item<double>();
    } else if (r_attr.isDouble()) {
        r_max = r_attr.toDouble();
    } else if (r_attr.isInt()) {
        r_max = static_cast<double>(r_attr.toInt());
    } else {
        throw std::runtime_error(
            "MaceInferencer: r_max has an unsupported type");
    }
    if (!(r_max > 0.0)) {
        throw std::runtime_error("MaceInferencer: r_max must be positive");
    }
    r_max_sq = torch::full({}, r_max * r_max,
                           torch::TensorOptions().dtype(dtype).device(device));

    if (!z_attr.isTensor()) {
        throw std::runtime_error(
            "MaceInferencer: atomic_numbers is not a tensor");
    }
    const auto table = z_attr.toTensor()
                           .detach()
                           .to(torch::kCPU)
                           .to(torch::kInt64)
                           .contiguous();
    if (table.dim() != 1 || table.numel() <= 0) {
        throw std::runtime_error(
            "MaceInferencer: atomic_numbers must be a non-empty 1-D tensor");
    }

    constexpr std::int64_t kMaxZ = 118;
    z_map.assign(static_cast<std::size_t>(kMaxZ + 1), -1);
    const auto acc = table.accessor<std::int64_t, 1>();
    for (std::int64_t i = 0; i < table.numel(); ++i) {
        const auto z = acc[i];
        if (z < 0 || z > kMaxZ) {
            throw std::runtime_error(
                "MaceInferencer: atomic number out of range: " +
                std::to_string(z));
        }
        z_map[static_cast<std::size_t>(z)] = i;
    }
    num_classes = table.numel();

    auto cpu_map = torch::empty({static_cast<std::int64_t>(z_map.size())},
                                torch::TensorOptions().dtype(torch::kInt64));
    std::memcpy(cpu_map.data_ptr<std::int64_t>(), z_map.data(),
                z_map.size() * sizeof(std::int64_t));
    z_map_device = cpu_map.to(device);
}

inline auto MaceInferencer::CheckInput(const ModelInput &input) const -> void {
    if (input.ptr.empty() || input.ptr.front() != 0) {
        throw std::runtime_error("MaceInferencer: ptr must start at 0");
    }
    if (static_cast<std::int64_t>(input.z.size()) != input.ptr.back()) {
        throw std::runtime_error("MaceInferencer: z length does not match ptr");
    }
    if (static_cast<std::int64_t>(input.positions.size()) !=
        input.ptr.back() * 3) {
        throw std::runtime_error(
            "MaceInferencer: positions length does not match ptr");
    }
    for (std::size_t i = 1; i < input.ptr.size(); ++i) {
        if (input.ptr[i] < input.ptr[i - 1]) {
            throw std::runtime_error("MaceInferencer: ptr is not monotonic");
        }
    }
}

#include "infer/mace_prepare.h"
#include "infer/mace_forward.h"

#endif // INFERENCER_MACE_H_
