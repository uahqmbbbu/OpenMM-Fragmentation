#pragma once

// scripted MACE-LES. 短程部分与普通 MACE 相同, 长程静电 (LES) 多出来的约定:
//   输入 dict 在 MACE 的键之外还要 pbc [结构数, 3] 和 head [结构数].
//   cell 的第 0 维必须等于 pbc 行数的 3 倍, 即 [结构数*3, 3];
//   [结构数, 3, 3] 会在 pbc 掩码那一行直接报错.
//   forward(data, training, compute_force, compute_virials, compute_stress,
//           compute_displacement, compute_hessian, compute_edge_forces,
//           compute_atomic_stresses, lammps_mliap, compute_bec)
//   输出仍取 energy (eV) 与 forces (eV/Å). les_energy / latent_charges
//   已经加进 energy 与 forces, 不再单独往外传.
//
// 碎片是孤立体系, 不是周期晶胞: pbc 全 false, cell 全零. 模型会据此把
// LES 切到实空间直接求和. 短程邻居表与普通 MACE 一样, shifts 保持 0,
// 不做周期像. 标签键 (energy/forces/stress/... 的监督值) 前向不读, 不填.
//
// 原子序数到 one-hot 的表来自模型属性 atomic_numbers, 截断来自 r_max (Å).
// 结构组成 (ptr, z) 全程不变, Prepare 按 batch_size 切 chunk, 之后每步
// Forward 只覆盖坐标并重算边.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>

#include <torch/script.h>

// 一个前向 chunk 的不变量与复用缓冲. 边缓冲首次前向时按实际边数分配,
// 之后不够才扩容; shifts / unit_shifts 恒零, 只在分配时清零一次.
struct MaceLesChunk {
    std::int64_t atom_begin{0}; // 在 ModelInput 里的起始原子
    std::int64_t atoms{0};
    std::int64_t edge_cap{0};

    torch::Tensor pinned_pos; // CPU (pinned) f64 [atoms, 3]
    torch::Tensor positions;  // device, 推理 dtype, [atoms, 3]
    torch::Tensor cell;       // device, [结构数*3, 3], 全零
    torch::Tensor ptr;        // device, i64
    torch::Tensor batch;      // device, i64
    torch::Tensor node_attrs; // device, one-hot
    torch::Tensor sys_mask;   // device, bool [atoms, atoms]: 同体系且非对角
    torch::Tensor pbc;        // device, bool [结构数, 3], 全 false
    torch::Tensor head;       // device, i64 [结构数], 全 0

    torch::Tensor edge_index;  // device, i64 [2, edge_cap]
    torch::Tensor shifts;      // device, [edge_cap, 3]
    torch::Tensor unit_shifts; // device, [edge_cap, 3]
};

class MaceLesInferencer : public Inferencer {
  public:
    MaceLesInferencer(const std::string &model_path,
                      const std::string &device_name,
                      const std::string &precision, int batch_size);
    MaceLesInferencer(const MaceLesInferencer &) = delete;
    auto operator=(const MaceLesInferencer &) -> MaceLesInferencer & = delete;

    auto Prepare(const ModelInput &input) -> void override;

    [[nodiscard]] auto Forward(const ModelInput &input) -> ModelOutput override;

  private:
    auto CheckInput(const ModelInput &input) const -> void;

    [[nodiscard]] auto BuildChunk(const ModelInput &input, std::int64_t begin,
                                  std::int64_t end) -> MaceLesChunk;
    auto RunChunk(MaceLesChunk &chunk, const ModelInput &input,
                  ModelOutput &out) -> void;

    torch::jit::script::Module model;
    torch::Device device;
    torch::ScalarType dtype{torch::kFloat32};
    int batch_size{1};
    torch::Tensor r_max_sq; // device 标量, 推理 dtype
    std::int64_t num_classes{0};
    std::vector<std::int64_t> z_map; // 原子序数 -> 模型类别, 缺的为 -1
    torch::Tensor z_map_device;

    std::vector<MaceLesChunk> chunks;
    std::vector<std::int64_t> ptr_cache;
    std::vector<int> z_cache;
    bool prepared{false};
};

inline MaceLesInferencer::MaceLesInferencer(const std::string &model_path,
                                            const std::string &device_name,
                                            const std::string &precision,
                                            int batch_size_in)
    : device(device_name), batch_size(batch_size_in) {
    if (model_path.empty()) {
        throw std::runtime_error("MaceLesInferencer: model path is empty");
    }
    if (batch_size < 1) {
        throw std::runtime_error("MaceLesInferencer: batch must be >= 1");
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
            "MaceLesInferencer: precision must be fp32 or fp64, got " +
            precision);
    }

    try {
        model = torch::jit::load(model_path);
    } catch (const c10::Error &err) {
        throw std::runtime_error("MaceLesInferencer: failed to load " +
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
            std::string("MaceLesInferencer: model has no r_max/atomic_numbers "
                        "(expected a scripted MACE-LES model): ") +
            err.what());
    }

    if (r_attr.isTensor()) {
        const auto &t = r_attr.toTensor();
        if (t.numel() != 1) {
            throw std::runtime_error(
                "MaceLesInferencer: r_max must be a scalar");
        }
        r_max = t.item<double>();
    } else if (r_attr.isDouble()) {
        r_max = r_attr.toDouble();
    } else if (r_attr.isInt()) {
        r_max = static_cast<double>(r_attr.toInt());
    } else {
        throw std::runtime_error(
            "MaceLesInferencer: r_max has an unsupported type");
    }
    if (!(r_max > 0.0)) {
        throw std::runtime_error("MaceLesInferencer: r_max must be positive");
    }
    r_max_sq = torch::full({}, r_max * r_max,
                           torch::TensorOptions().dtype(dtype).device(device));

    if (!z_attr.isTensor()) {
        throw std::runtime_error(
            "MaceLesInferencer: atomic_numbers is not a tensor");
    }
    const auto table = z_attr.toTensor()
                           .detach()
                           .to(torch::kCPU)
                           .to(torch::kInt64)
                           .contiguous();
    if (table.dim() != 1 || table.numel() <= 0) {
        throw std::runtime_error(
            "MaceLesInferencer: atomic_numbers must be a non-empty 1-D tensor");
    }

    constexpr std::int64_t kMaxZ = 118;
    z_map.assign(static_cast<std::size_t>(kMaxZ + 1), -1);
    const auto acc = table.accessor<std::int64_t, 1>();
    for (std::int64_t i = 0; i < table.numel(); ++i) {
        const auto z = acc[i];
        if (z < 0 || z > kMaxZ) {
            throw std::runtime_error(
                "MaceLesInferencer: atomic number out of range: " +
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

inline auto MaceLesInferencer::CheckInput(const ModelInput &input) const
    -> void {
    if (input.ptr.empty() || input.ptr.front() != 0) {
        throw std::runtime_error("MaceLesInferencer: ptr must start at 0");
    }
    if (static_cast<std::int64_t>(input.z.size()) != input.ptr.back()) {
        throw std::runtime_error(
            "MaceLesInferencer: z length does not match ptr");
    }
    if (static_cast<std::int64_t>(input.positions.size()) !=
        input.ptr.back() * 3) {
        throw std::runtime_error(
            "MaceLesInferencer: positions length does not match ptr");
    }
    for (std::size_t i = 1; i < input.ptr.size(); ++i) {
        if (input.ptr[i] < input.ptr[i - 1]) {
            throw std::runtime_error("MaceLesInferencer: ptr is not monotonic");
        }
    }
}

#include "infer/mace_les_forward.h"
#include "infer/mace_les_prepare.h"
