#pragma once

// 蛋白片段的 HotPP 推理：每种 Amino 一个 TorchScript 模型（模型前缀 + 名称 +
// .pt），片段按 ModelInput::kind 交给对应模型，同类片段每 batch 个一批计算。
// 只加载体系中出现的类别。
//
// 模型约定（与 LAMMPS FRAGPROTEIN 训练所用的一致）：
//   输入 coordinate（Angstrom）、atomic_number（元素序号 H/C/N/O/S = 0…4，
//   不是原子序数）、idx_i/idx_j（同一片段内截断半径内的有序原子对）、
//   ghost_neigh（非周期时同 idx_j）、batch
//   输出 energy_p、forces_p = -dE/dcoordinate；ACE_NME 模型的能量为
//   Hartree，其余为 eV，力为对应能量单位每 Angstrom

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
        double energy_scale{1.0};  // 模型能量 -> kJ/mol
        double force_scale{1.0};   // 模型力 -> kJ/mol/nm
    };

    // 同一类别的一批片段
    struct Chunk {
        int kind{0};
        std::vector<std::int64_t> frags; // 在 ModelInput 中的片段序号
        std::int64_t frag_atoms{0};      // 每个片段的原子数（同类相同）
        std::int64_t atoms{0};

        torch::Tensor pinned_pos;
        torch::Tensor positions;
        torch::Tensor species;
        torch::Tensor batch;
        torch::Tensor pair_mask; // [frag_atoms, frag_atoms]，不同原子
    };

    auto LoadModel(Amino amino) -> std::unique_ptr<KindModel>;
    auto CheckInput(const ModelInput &input) const -> void;
    auto BuildChunk(const ModelInput &input, int kind,
                    std::vector<std::int64_t> frags) -> Chunk;
    auto RunChunk(Chunk &chunk, const ModelInput &input, ModelOutput &output)
        -> void;

    std::string model_prefix;
    torch::Device device;
    torch::ScalarType dtype;
    int batch_size;

    std::array<std::unique_ptr<KindModel>, kAminoCount> models;
    std::array<std::int64_t, kAminoCount> kind_counts{};
    std::vector<Chunk> chunks;
    std::vector<std::int64_t> ptr_cache;
    std::vector<int> kind_cache;
    std::vector<int> z_cache;
    bool prepared{false};
};
