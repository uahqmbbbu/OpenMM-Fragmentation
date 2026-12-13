#pragma once

// 蛋白片段的 HotPP 推理（加速版，client-protein-merged）：21 类原模型的权重
// 合成一个 TorchScript 网络（script/hotpp_merge.py export 导出），全部
// 片段按块交给它一次算出能量与力。CUDA 上每步的全部计算录成一张 CUDA Graph，
// 每步只拷入坐标、replay、拷出结果。结果与基础版（infer/protein_inferencer.h）
// 只差舍入误差。
//
// 固定形状的边：CUDA Graph 要求每步形状不变，每个片段的边数固定为上限，空位
// 用截断外的原子对补齐（截断函数使其贡献为 0）。上限在首次 Forward 时按当时
// 构型实测截断内的边数，加余量；截断内的边数超过上限时扩大上限、重新划分块并
// 重新录图，重算该步。CPU 设备、关闭 CUDA Graph 或录图失败时，每步直接执行同样
// 的计算，结果相同。
//
// 合并文件里记有各原模型文件的 SHA-1，加载时与 model_prefix 下的原模型逐一
// 核对，原模型换过时报错，需重新导出

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fragment/protein_residues.h"
#include "infer/infer.h"

#include <torch/script.h>

class MergedProteinInferencer final : public Inferencer {
  public:
    // max_edges：每块的边数上限，0 为全部片段一块；tile_size：网络内按类别
    // 打包的行数
    MergedProteinInferencer(const std::string &model_prefix,
                            const std::string &merged_path,
                            const std::string &device,
                            const std::string &precision, int tile_size,
                            std::int64_t max_edges, bool cuda_graph = true);
    ~MergedProteinInferencer() override;
    MergedProteinInferencer(const MergedProteinInferencer &) = delete;
    auto operator=(const MergedProteinInferencer &)
        -> MergedProteinInferencer & = delete;
    MergedProteinInferencer(MergedProteinInferencer &&) = delete;
    auto operator=(MergedProteinInferencer &&)
        -> MergedProteinInferencer & = delete;

    auto Prepare(const ModelInput &input) -> void override;
    [[nodiscard]] auto Forward(const ModelInput &input) -> ModelOutput override;

    // 各类别的片段数，未出现的类别为 0
    [[nodiscard]] auto KindCounts() const
        -> const std::array<std::int64_t, kAminoCount> & {
        return kind_counts;
    }
    // 计算方式的说明，供 client 输出
    [[nodiscard]] auto PathNote() const -> std::string;

  private:
    // 同一类别的一段连续片段（最多 64 个），边在其中统一排序取上限
    struct EdgeChunk {
        std::int64_t count{0};      // 片段数
        std::int64_t frag_atoms{0}; // 每个片段的原子数
        std::int64_t atom_offset{0}; // 在块内原子中的起始位置
        std::int64_t cap{0};         // 每步传给网络的边数
        torch::Tensor cutoff_sq;
        torch::Tensor pair_mask; // [frag_atoms, frag_atoms]，不同原子
        // 候选原子对：片段内全部不同原子的有序对，按 (片段, i, j) 行优先排列。
        // pair_flat 为其在 [片段, i, j] 距离矩阵中的扁平序号，pair_i/pair_j
        // 为块内原子序号
        torch::Tensor pair_flat;
        torch::Tensor pair_i;
        torch::Tensor pair_j;
    };

    // 网络一次处理的一块片段
    struct Block {
        c10::Dict<std::string, torch::Tensor> layout; // 在 device 上
        torch::Tensor atom_input;   // 块内原子在打包坐标中的序号
        torch::Tensor fragment_ids; // 块内片段在 ModelInput 中的序号
        torch::Tensor species;
        torch::Tensor kind;
        torch::Tensor batch;
        std::int64_t fragments{0};
        std::vector<EdgeChunk> chunks;
        std::int64_t first_chunk{0}; // 在全部 chunk 中的起始序号
    };

    struct GraphState; // CUDA Graph

    auto LoadNetwork(const std::string &model_prefix,
                     const std::string &merged_path) -> void;
    [[nodiscard]] auto CountWithin() const -> std::vector<std::int64_t>;
    auto Plan(const std::vector<std::int64_t> &within) -> void;
    auto Step() -> void;
    auto RecordGraph() -> bool;
    auto DisableGraph(const std::string &reason) -> void;

    torch::jit::script::Module network;
    torch::Device device;
    torch::ScalarType dtype;
    int tile_size;
    std::int64_t max_edges;
    std::array<double, kAminoCount> cutoff{};
    std::array<std::vector<int>, kAminoCount> elements; // 各类支持的原子序数

    std::array<std::int64_t, kAminoCount> kind_counts{};
    std::vector<std::int64_t> ptr_cache;
    std::vector<int> kind_cache;
    std::vector<int> z_cache;
    bool prepared{false};

    torch::Tensor pinned_positions; // 全部原子坐标（nm，fp64），按输入顺序
    torch::Tensor positions;        // 全部原子坐标（Angstrom），在 device 上
    torch::Tensor species_all;      // 全部原子的元素序号，在 device 上
    std::vector<std::int64_t> caps; // 各片段的边数上限，0 表示尚未确定
    std::vector<Block> blocks;
    std::int64_t chunk_count{0};

    torch::Tensor results; // 各片段能量 [F] 后接各原子的力 [3N]，在 device 上
    torch::Tensor results_host;
    torch::Tensor edge_counts; // 各 chunk 截断内的边数，在 device 上
    torch::Tensor edge_counts_host;

    bool use_graph{false};  // 仍打算录图
    std::string graph_note; // 不录图的原因
    std::unique_ptr<GraphState> graph;
};
