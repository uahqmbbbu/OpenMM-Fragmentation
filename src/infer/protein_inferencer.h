#pragma once

// 蛋白片段的 HotPP 推理（基础版，client-protein-torch）：每种 Amino 一个
// TorchScript 原模型，片段按 ModelInput::kind 交给对应模型，同类片段每 batch
// 个一批，一批接一批调用模型的 forward；边只取截断半径内的原子对。只加载体系
// 中出现的类别。模型目录与模型约定见 infer/protein_common.h。
//
// 21 类合成一个网络的加速版见 infer/merged_protein_inferencer.h

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fragment/protein_residues.h"
#include "infer/infer.h"

#include <torch/script.h>

class ProteinInferencer final : public Inferencer {
  public:
    ProteinInferencer(std::string model_prefix, const std::string &device,
                      const std::string &precision, int batch_size);

    // 按 input 的片段类别加载模型并分批；片段原子数须与类别相符
    auto Prepare(const ModelInput &input) -> void override;
    [[nodiscard]] auto Forward(const ModelInput &input) -> ModelOutput override;

    // 各类别的片段数，未出现的类别为 0
    [[nodiscard]] auto KindCounts() const
        -> const std::array<std::int64_t, kAminoCount> & {
        return kind_counts;
    }

  private:
    struct KindModel {
        torch::jit::script::Module module;
        double cutoff{0.0};
        torch::Tensor cutoff_sq;
        std::vector<int> elements; // 模型支持的原子序数
    };

    // 同一类别的一批片段
    struct Chunk {
        int kind{0};
        std::vector<std::int64_t> frags; // 在 ModelInput 中的片段序号
        std::int64_t frag_atoms{0};      // 每个片段的原子数（同类相同）
        std::int64_t atoms{0};
        std::int64_t atom_offset{0}; // 在打包坐标中的起始原子

        torch::Tensor positions; // 打包坐标中本批的一段，[atoms, 3]
        torch::Tensor species;
        torch::Tensor batch;
        torch::Tensor pair_mask; // [frag_atoms, frag_atoms]，不同原子
    };

    auto LoadModel(Amino amino) -> std::unique_ptr<KindModel>;
    auto BuildChunk(const ModelInput &input, int kind,
                    std::vector<std::int64_t> frags) -> Chunk;
    auto LoadPositions(const ModelInput &input) -> void;
    auto RunChunk(Chunk &chunk, const ModelInput &input, ModelOutput &output)
        -> void;

    std::string model_prefix;
    torch::Device device;
    torch::ScalarType dtype;
    int batch_size;

    std::array<std::unique_ptr<KindModel>, kAminoCount> models;
    std::array<std::int64_t, kAminoCount> kind_counts{};
    std::vector<Chunk> chunks;
    torch::Tensor pinned_positions; // 打包坐标（nm，fp64），CUDA 时为锁页内存
    torch::Tensor positions;        // 打包坐标（Angstrom），在 device 上
    std::vector<std::int64_t> ptr_cache;
    std::vector<int> kind_cache;
    std::vector<int> z_cache;
    bool prepared{false};
};
