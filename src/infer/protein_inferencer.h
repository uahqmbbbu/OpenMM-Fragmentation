#pragma once

// 蛋白片段的 HotPP 推理：每种 Amino 一个 TorchScript 模型，片段按
// ModelInput::kind 交给对应模型，同类片段每 batch 个一批计算。只加载体系中
// 出现的类别。
//
// 模型目录沿用合作方发布的结构：<目录>/<名称>/lammps-infer.pt，名称为
// ACE-NME、ALA、…、VAL（重叠片段的目录名用连字符）。
//
// 模型约定（与 LAMMPS FRAGPROTEIN 训练所用的一致）：
//   输入 coordinate（Angstrom）、atomic_number（元素序号 H/C/N/O/S = 0…4，
//   不是原子序数）、idx_i/idx_j（同一片段内截断半径内的有序原子对）、
//   ghost_neigh（非周期时同 idx_j）、batch
//   输出 energy_p（eV）、forces_p = -dE/dcoordinate（eV/Angstrom）。
//   旧模型集（<名称>.pt 平铺在一个目录）中 ACE_NME 输出 Hartree，不能再用
//
// 两条计算路径（见 PROTEIN_INFER_SPEEDUP.md 第 2、3 节）：
//   - CUDA Graph（CUDA 设备默认）：每批的边数固定为上限 E_cap，空位用截断外
//     的原子对补齐（截断函数使其贡献为 0）；全部批录成一张 CUDA Graph，每步
//     只拷入坐标、replay、拷出结果。上限在首次 Forward 时按当时构型实测；
//     截断内的边数超过上限时扩大上限、重新录图并重算该步
//   - 逐次调用（CPU 设备、关闭 CUDA Graph 或录图失败时）：每批每步调用一次
//     模型的 forward，边只取截断内的原子对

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
    // cuda_graph 为 false 时总走逐次调用路径
    ProteinInferencer(std::string model_prefix, const std::string &device,
                      const std::string &precision, int batch_size,
                      bool cuda_graph = true);
    ~ProteinInferencer() override;
    ProteinInferencer(const ProteinInferencer &) = delete;
    auto operator=(const ProteinInferencer &) -> ProteinInferencer & = delete;
    ProteinInferencer(ProteinInferencer &&) = delete;
    auto operator=(ProteinInferencer &&) -> ProteinInferencer & = delete;

    // 按 input 的片段类别加载模型并分批；片段原子数须与类别相符
    auto Prepare(const ModelInput &input) -> void override;
    [[nodiscard]] auto Forward(const ModelInput &input) -> ModelOutput override;

    // 各类别的片段数，未出现的类别为 0
    [[nodiscard]] auto KindCounts() const
        -> const std::array<std::int64_t, kAminoCount> & {
        return kind_counts;
    }
    // 计算路径的说明，供 client 输出
    [[nodiscard]] auto PathNote() const -> std::string;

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

        // 以下只用于 CUDA Graph 路径
        // 候选原子对：片段内全部不同原子的有序对，按 (片段, i, j) 行优先排列。
        // pair_flat 为其在 [片段, i, j] 距离矩阵中的扁平序号，pair_i/pair_j
        // 为本批内的原子序号
        torch::Tensor pair_flat;
        torch::Tensor pair_i;
        torch::Tensor pair_j;
        std::int64_t edge_cap{0};      // 每步传给模型的边数
        std::int64_t result_offset{0}; // 在打包结果中的起始位置
    };

    struct GraphState; // CUDA Graph 及录制所用的 stream

    auto LoadModel(Amino amino) -> std::unique_ptr<KindModel>;
    auto CheckInput(const ModelInput &input) const -> void;
    auto BuildChunk(const ModelInput &input, int kind,
                    std::vector<std::int64_t> frags) -> Chunk;
    auto LoadPositions(const ModelInput &input) -> void;
    [[nodiscard]] auto PairsWithin(const Chunk &chunk) const -> torch::Tensor;
    auto RunChunk(Chunk &chunk, const ModelInput &input, ModelOutput &output)
        -> void;
    auto StoreChunk(const Chunk &chunk, const ModelInput &input,
                    const double *energy, const double *forces,
                    ModelOutput &output) const -> void;

    // CUDA Graph 路径
    auto SetupGraph() -> bool;
    auto RecordGraph() -> bool;
    auto GraphBody() -> void;
    auto DisableGraph(const std::string &reason) -> void;
    auto RunGraph(const ModelInput &input, ModelOutput &output) -> bool;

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

    bool use_graph{false};  // 仍打算走 CUDA Graph 路径
    std::string graph_note; // 不走 CUDA Graph 的原因
    torch::Tensor results;  // 打包的各批能量与力，在 device 上
    torch::Tensor results_host;
    torch::Tensor edge_counts; // 各批截断内的边数，在 device 上
    torch::Tensor edge_counts_host;
    std::unique_ptr<GraphState> graph;
};
