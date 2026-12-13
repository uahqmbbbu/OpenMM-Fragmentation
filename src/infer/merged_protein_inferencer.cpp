#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <c10/util/hash.h>
#include <torch/cuda.h>

// CUDA Graph 需要 libtorch 的 CUDA 头文件（其中引用 CUDA runtime 的头文件），
// CMake 找到它们时才定义 PROTEIN_CUDA_GRAPH；否则 CUDA 设备上也每步直接计算
#ifdef PROTEIN_CUDA_GRAPH
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include "infer/merged_protein_inferencer.h"
#include "infer/protein_common.h"
#include "unit.h"

namespace {

constexpr const char *kWho = "MergedProteinInferencer";
// 片段的边数上限 = 截断内的边数 + 余量，余量取 kEdgeMargin 比例与 kEdgeSlack
// 条中较大者，且不超过候选原子对总数（此时不可能溢出）
constexpr double kEdgeMargin = 0.1;
constexpr std::int64_t kEdgeSlack = 16;
// 录图前在录制 stream 上的预热次数
constexpr int kGraphWarmup = 2;

auto EdgeCap(std::int64_t within, std::int64_t candidates) -> std::int64_t {
    const auto margin = std::max(
        static_cast<std::int64_t>(std::ceil(kEdgeMargin *
                                            static_cast<double>(within))),
        kEdgeSlack);
    return std::min(within + margin, candidates);
}

// 合并文件中的类别名：与原模型子目录名相同
auto KindName(int kind) -> std::string {
    const auto amino = static_cast<Amino>(kind);
    return amino == Amino::ACE_NME ? "ACE-NME" : std::string(AminoName(amino));
}

auto FileSha1(const std::string &path) -> std::string {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(std::string(kWho) + ": cannot read " + path);
    }
    const std::string contents{std::istreambuf_iterator<char>(file),
                               std::istreambuf_iterator<char>()};
    c10::sha1 hash{contents};
    return hash.str();
}

auto ElapsedSeconds(std::chrono::steady_clock::time_point begin) -> double {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         begin)
        .count();
}

} // namespace

#ifdef PROTEIN_CUDA_GRAPH
namespace {

// 错误信息的一行摘要：一般取首行；TorchScript 解释器的错误首行只是固定的
// 提示，取其后第一行形如 "RuntimeError: ..." 的原因（末尾常是 CUDA 的
// 调试提示，不能取末行）
auto ErrorSummary(const std::string &what) -> std::string {
    std::istringstream lines(what);
    std::string first;
    std::getline(lines, first);
    if (!first.starts_with(
            "The following operation failed in the TorchScript")) {
        return first;
    }
    for (std::string line; std::getline(lines, line);) {
        const auto colon = line.find(": ");
        if (colon != std::string::npos && colon >= 5 &&
            line.compare(colon - 5, 5, "Error") == 0 &&
            line.find(' ') > colon) {
            return line;
        }
    }
    return first;
}

// 录制失败时补做 CUDAGraph 漏掉的清理。PyTorch 2.5 的 capture_end 在
// cudaStreamEndCapture 报错时直接抛出，跳过了其后的收尾：
//   - endAllocateToPool：has_graph_ 与 has_graph_exec_ 也都还是 false，
//     reset() 因而不释放私有内存池。池里的显存一直占着，allocator 还停留在
//     “录制中”的状态，此后不再把缓存的显存还给驱动（包括显存不足时的重试）
//   - 随机数生成器的 capture_epilogue：capture_begin 已把注册到本图的生成器
//     （至少有默认的 CUDA 生成器）置为录制状态，不恢复的话之后在录制之外
//     调用 torch.rand 等会报 "Offset increment outside graph capture"
// has_graph_ 与已注册的生成器都是 protected 成员，借派生类读取
class RecordingGraph final : public at::cuda::CUDAGraph {
  public:
    // 录制用自己申请的内存池，失败时据此清理
    auto Begin(c10::DeviceIndex device_index) -> void {
        capture_device = device_index;
        capture_pool = at::cuda::graph_pool_handle();
        began = true;
        capture_begin(capture_pool);
    }

    // capture_begin 之后任一步失败时调用，之后再销毁对象
    auto CleanUpFailedCapture() -> void {
        if (!began) { return; }
        // capture_epilogue 只做这一件事；它不是导出符号，直接改公开的成员。
        // 已经执行过 epilogue 时再置一次 false 也无妨
        for (const auto &entry : captured_generator_states_) {
            entry.first->capturing_ = false;
        }
        namespace allocator = c10::cuda::CUDACachingAllocator;
        // capture_end 已结束分配时这里会抛出，忽略即可
        try {
            allocator::endAllocateToPool(capture_device, capture_pool);
        } catch (const std::exception &) {}
        // 已有图时由 reset() 释放，这里再释放会重复递减引用计数
        if (!has_graph_ && !has_graph_exec_) {
            try {
                allocator::releasePool(capture_device, capture_pool);
            } catch (const std::exception &) {}
        }
        began = false;
    }

  private:
    c10::DeviceIndex capture_device{0};
    c10::cuda::MempoolId_t capture_pool{0, 0};
    bool began{false};
};

} // namespace

struct MergedProteinInferencer::GraphState {
    RecordingGraph graph;
    // 在当前 stream 上 replay
    auto Replay() -> void { graph.replay(); }
};
#else
// 不带 CUDA 头文件编译时 use_graph 恒为 false，不会创建
struct MergedProteinInferencer::GraphState {
    auto Replay() -> void {}
};
#endif

MergedProteinInferencer::MergedProteinInferencer(
    const std::string &model_prefix, const std::string &merged_path,
    const std::string &device_name, const std::string &precision,
    int tile_size_in, std::int64_t max_edges_in, bool cuda_graph)
    : device(device_name),
      dtype(protein_infer::ParsePrecision(precision, kWho)),
      tile_size(tile_size_in), max_edges(max_edges_in) {
    if (tile_size < 1) {
        throw std::runtime_error("MergedProteinInferencer: tile must be >= 1");
    }
    if (max_edges < 0) {
        throw std::runtime_error(
            "MergedProteinInferencer: max edges must be >= 0");
    }
    // 关闭 TorchScript 图优化（进程级设置）：合并网络开启优化后反而略慢，
    // 首次调用还要剖析与融合编译
    torch::jit::setGraphExecutorOptimize(false);
    LoadNetwork(model_prefix, merged_path);

    if (!device.is_cuda()) {
        graph_note = "not a CUDA device";
    } else if (!cuda_graph) {
        graph_note = "CUDA graph turned off";
    } else {
#ifdef PROTEIN_CUDA_GRAPH
        use_graph = true;
#else
        graph_note = "client built without CUDA headers";
#endif
    }
}

MergedProteinInferencer::~MergedProteinInferencer() = default;

auto MergedProteinInferencer::LoadNetwork(const std::string &model_prefix,
                                          const std::string &merged_path)
    -> void {
    try {
        // 直接载入到目标设备；合成的径向权重为 fp64，必须从文件载入后再转
        // 精度，不能从已转成 fp32 的网络转回 fp64
        network = torch::jit::load(merged_path, device);
    } catch (const std::exception &error) {
        throw std::runtime_error("MergedProteinInferencer: failed to load " +
                                 merged_path + " (" + error.what() + ")");
    }
    if (!network.hasattr("source_sha1") || !network.hasattr("kind_names") ||
        !network.hasattr("kind_cutoff") || !network.hasattr("kind_elements") ||
        !network.find_method("energy_forces") ||
        !network.find_method("prepare_plan")) {
        throw std::runtime_error(
            "MergedProteinInferencer: " + merged_path +
            " is not a merged network for this client; export it with "
            "script/hotpp_merge.py export <models> --merged <file>");
    }
    const auto names = network.attr("kind_names").toListRef();
    const auto cutoffs = network.attr("kind_cutoff").toDoubleVector();
    const auto element_lists = network.attr("kind_elements").toListRef();
    const auto hashes = network.attr("source_sha1").toListRef();
    if (names.size() != kAminoCount || cutoffs.size() != kAminoCount ||
        element_lists.size() != kAminoCount || hashes.size() != kAminoCount) {
        throw std::runtime_error("MergedProteinInferencer: " + merged_path +
                                 " does not hold " +
                                 std::to_string(kAminoCount) + " kinds");
    }
    for (std::size_t kind = 0; kind < kAminoCount; ++kind) {
        const auto name = KindName(static_cast<int>(kind));
        if (names[kind].toStringRef() != name) {
            std::ostringstream message;
            message << "MergedProteinInferencer: kind " << kind << " of "
                    << merged_path << " is " << names[kind].toStringRef()
                    << ", expected " << name;
            throw std::runtime_error(message.str());
        }
        if (!(cutoffs[kind] > 0.0)) {
            throw std::runtime_error("MergedProteinInferencer: cutoff of " +
                                     name + " must be positive");
        }
        cutoff[kind] = cutoffs[kind];
        for (const auto z : element_lists[kind].toIntVector()) {
            elements[kind].push_back(static_cast<int>(z));
        }
        // 合并文件必须由 model_prefix 下的这套原模型导出
        const auto path =
            protein_infer::ModelPath(model_prefix, static_cast<Amino>(kind));
        if (FileSha1(path) != hashes[kind].toStringRef()) {
            std::ostringstream message;
            message << "MergedProteinInferencer: " << path
                    << " differs from the model " << merged_path
                    << " was exported from; re-export it with "
                       "script/hotpp_merge.py export <models> --merged <file>";
            throw std::runtime_error(message.str());
        }
    }
    network.to(device, dtype);
    network.eval();
}

auto MergedProteinInferencer::Prepare(const ModelInput &input) -> void {
    // 以 device 为当前设备：多卡时 "cuda:1" 的推理与临时张量不落到 0 号卡
    const c10::DeviceGuard device_guard(device);
    protein_infer::CheckInput(input, kWho);
    prepared = false;
    graph.reset();
    blocks.clear();
    chunk_count = 0;
    kind_counts.fill(0);

    std::vector<std::int64_t> species;
    species.reserve(input.z.size());
    r_max = 0.0;
    for (std::size_t frag = 0; frag < input.kind.size(); ++frag) {
        const auto kind = static_cast<std::size_t>(input.kind[frag]);
        ++kind_counts[kind];
        r_max = std::max(r_max, cutoff[kind]);
        for (auto atom = input.ptr[frag]; atom < input.ptr[frag + 1]; ++atom) {
            const int z = input.z[static_cast<std::size_t>(atom)];
            const int index = protein_infer::SpeciesOf(z);
            if (index < 0 ||
                std::ranges::find(elements[kind], z) == elements[kind].end()) {
                throw std::runtime_error(
                    "MergedProteinInferencer: atomic number " +
                    std::to_string(z) + " is not in the " +
                    KindName(static_cast<int>(kind)) + " model");
            }
            species.push_back(index);
        }
    }

    const auto atoms = static_cast<std::int64_t>(input.z.size());
    const auto fragments = static_cast<std::int64_t>(input.kind.size());
    const auto host = torch::TensorOptions()
                          .device(torch::kCPU)
                          .pinned_memory(device.is_cuda());
    pinned_positions = torch::empty({atoms, 3}, host.dtype(torch::kFloat64));
    positions = torch::empty(
        {atoms, 3}, torch::TensorOptions().dtype(dtype).device(device));
    species_all = torch::tensor(
        species, torch::TensorOptions().dtype(torch::kInt64).device(device));
    results = torch::zeros({fragments + 3 * atoms},
                           torch::TensorOptions().dtype(dtype).device(device));
    results_host = torch::empty({fragments + 3 * atoms}, host.dtype(dtype));
    caps.assign(input.kind.size(), 0);

    ptr_cache = input.ptr;
    kind_cache = input.kind;
    z_cache = input.z;
    prepared = true;
}

// 当前坐标下各片段截断内的原子对数（不含 i == j），与 Step 中建边的判据相同
auto MergedProteinInferencer::CountWithin() const
    -> std::vector<std::int64_t> {
    const torch::NoGradGuard guard;
    std::vector<std::int64_t> within(kind_cache.size(), 0);
    std::array<std::vector<std::int64_t>, kAminoCount> by_kind;
    for (std::size_t frag = 0; frag < kind_cache.size(); ++frag) {
        by_kind[static_cast<std::size_t>(kind_cache[frag])].push_back(
            static_cast<std::int64_t>(frag));
    }
    for (std::size_t kind = 0; kind < kAminoCount; ++kind) {
        const auto &frags = by_kind[kind];
        if (frags.empty()) { continue; }
        const auto n = protein_infer::ExpectedAtoms(static_cast<int>(kind));
        std::vector<std::int64_t> atoms;
        for (const auto frag : frags) {
            for (auto atom = ptr_cache[static_cast<std::size_t>(frag)];
                 atom < ptr_cache[static_cast<std::size_t>(frag) + 1]; ++atom) {
                atoms.push_back(atom);
            }
        }
        const auto index = torch::tensor(
            atoms, torch::TensorOptions().dtype(torch::kInt64).device(device));
        const auto grouped =
            positions.index_select(0, index)
                .view({static_cast<std::int64_t>(frags.size()), n, 3});
        const auto difference = grouped.unsqueeze(2) - grouped.unsqueeze(1);
        const auto squared_distance = (difference * difference).sum(-1);
        const auto cutoff_sq = torch::full(
            {}, cutoff[kind] * cutoff[kind],
            torch::TensorOptions().dtype(dtype).device(device));
        const auto off_diagonal = ~torch::eye(
            n, torch::TensorOptions().dtype(torch::kBool).device(device));
        const auto counts = ((squared_distance < cutoff_sq) & off_diagonal)
                                .sum({1, 2})
                                .to(torch::kCPU, torch::kInt64)
                                .contiguous();
        const auto *values = counts.data_ptr<std::int64_t>();
        for (std::size_t local = 0; local < frags.size(); ++local) {
            within[static_cast<std::size_t>(frags[local])] = values[local];
        }
    }
    return within;
}

// 按各片段截断内的边数定上限（只增不减），由网络的 prepare_plan 在 CPU 上
// 划分块，再在 device 上准备各块的布局与候选原子对
auto MergedProteinInferencer::Plan(const std::vector<std::int64_t> &within)
    -> void {
    graph.reset();
    blocks.clear();
    chunk_count = 0;

    const auto fragments = static_cast<std::int64_t>(kind_cache.size());
    const std::vector<std::int64_t> kinds(kind_cache.begin(), kind_cache.end());
    std::vector<std::int64_t> atoms(kind_cache.size());
    std::int64_t within_total = 0;
    std::int64_t cap_total = 0;
    for (std::size_t frag = 0; frag < kind_cache.size(); ++frag) {
        atoms[frag] = ptr_cache[frag + 1] - ptr_cache[frag];
        caps[frag] = std::max(
            caps[frag], EdgeCap(within[frag], atoms[frag] * (atoms[frag] - 1)));
        within_total += within[frag];
        cap_total += caps[frag];
    }
    const auto cpu_int = torch::TensorOptions().dtype(torch::kInt64);
    const auto plan =
        network
            .run_method("prepare_plan", torch::tensor(kinds, cpu_int),
                        torch::tensor(atoms, cpu_int),
                        torch::tensor(caps, cpu_int), max_edges,
                        static_cast<std::int64_t>(tile_size),
                        std::string("kind"))
            .toList();

    const auto int_options =
        torch::TensorOptions().dtype(torch::kInt64).device(device);
    std::int64_t planned_fragments = 0;
    for (const c10::IValue entry : plan) {
        Block block;
        const auto layout = entry.toGenericDict();
        for (const auto &item : layout) {
            block.layout.insert(item.key().toStringRef(),
                                item.value().toTensor().to(device));
        }
        const auto cpu = [&](const char *key) {
            return layout.at(key).toTensor().to(torch::kInt64).contiguous();
        };
        block.atom_input = block.layout.at("_atom_input");
        block.fragment_ids = block.layout.at("_fragment_ids");
        block.kind = block.layout.at("_kind");
        block.batch = block.layout.at("_batch");
        block.species = species_all.index_select(0, block.atom_input);
        block.fragments = block.fragment_ids.numel();
        planned_fragments += block.fragments;

        // 块内原子按片段依次排列；chunk 为其中同类的一段连续片段
        const auto chunk_caps = cpu("_chunk_caps");
        const auto chunk_frags = cpu("_chunk_fragments");
        const auto chunk_kinds = cpu("_chunk_kinds");
        std::int64_t atom_offset = 0;
        for (std::int64_t c = 0; c < chunk_caps.numel(); ++c) {
            EdgeChunk chunk;
            const auto kind =
                static_cast<int>(chunk_kinds[c].item<std::int64_t>());
            const auto n = protein_infer::ExpectedAtoms(kind);
            chunk.count = chunk_frags[c].item<std::int64_t>();
            chunk.frag_atoms = n;
            chunk.atom_offset = atom_offset;
            chunk.cap = chunk_caps[c].item<std::int64_t>();
            chunk.cutoff_sq = torch::full(
                {}, cutoff[static_cast<std::size_t>(kind)] *
                        cutoff[static_cast<std::size_t>(kind)],
                torch::TensorOptions().dtype(dtype).device(device));
            std::vector<std::int64_t> pair_flat;
            std::vector<std::int64_t> pair_i;
            std::vector<std::int64_t> pair_j;
            const auto pairs =
                static_cast<std::size_t>(chunk.count * n * (n - 1));
            pair_flat.reserve(pairs);
            pair_i.reserve(pairs);
            pair_j.reserve(pairs);
            for (std::int64_t frag = 0; frag < chunk.count; ++frag) {
                for (std::int64_t i = 0; i < n; ++i) {
                    for (std::int64_t j = 0; j < n; ++j) {
                        if (i == j) { continue; }
                        pair_flat.push_back((frag * n + i) * n + j);
                        pair_i.push_back(atom_offset + frag * n + i);
                        pair_j.push_back(atom_offset + frag * n + j);
                    }
                }
            }
            if (chunk.cap < 1 || chunk.cap > static_cast<std::int64_t>(pairs)) {
                throw std::runtime_error(
                    "MergedProteinInferencer: invalid edge cap in the plan");
            }
            chunk.pair_flat = torch::tensor(pair_flat, int_options);
            chunk.pair_i = torch::tensor(pair_i, int_options);
            chunk.pair_j = torch::tensor(pair_j, int_options);
            atom_offset += chunk.count * n;
            block.chunks.push_back(std::move(chunk));
        }
        if (atom_offset != block.atom_input.numel()) {
            throw std::runtime_error(
                "MergedProteinInferencer: plan chunks do not cover the block");
        }
        block.first_chunk = chunk_count;
        chunk_count += static_cast<std::int64_t>(block.chunks.size());
        blocks.push_back(std::move(block));
    }
    if (planned_fragments != fragments) {
        throw std::runtime_error(
            "MergedProteinInferencer: plan does not cover all fragments");
    }
    edge_counts = torch::zeros({chunk_count}, int_options);
    edge_counts_host = torch::empty(
        {chunk_count}, torch::TensorOptions()
                           .dtype(torch::kInt64)
                           .pinned_memory(device.is_cuda()));
    std::cout << "merged network plan: " << blocks.size() << " blocks, "
              << within_total << " edges within cutoff, " << cap_total
              << " edges per step" << std::endl;
}

// 每步的全部计算，录图前的预热与录制也调用它。只用固定形状的运算，不把
// 任何值取回 CPU：
//   - 建边：各 chunk 截断内的原子对稳定排序到前面，取前 cap 个，空位由截断外
//     的原子对补齐；截断内的边数写进 edge_counts，与结果一起取回
//   - 网络的 energy_forces 给出块内各片段的能量与各原子的力，按输入顺序写进
//     results
auto MergedProteinInferencer::Step() -> void {
    const auto fragments = static_cast<std::int64_t>(kind_cache.size());
    const auto atoms = static_cast<std::int64_t>(z_cache.size());
    for (const auto &block : blocks) {
        const auto coordinate = positions.index_select(0, block.atom_input);
        std::vector<torch::Tensor> edges_i;
        std::vector<torch::Tensor> edges_j;
        {
            const torch::NoGradGuard guard;
            for (std::size_t c = 0; c < block.chunks.size(); ++c) {
                const auto &chunk = block.chunks[c];
                const auto grouped =
                    coordinate
                        .narrow(0, chunk.atom_offset,
                                chunk.count * chunk.frag_atoms)
                        .view({chunk.count, chunk.frag_atoms, 3});
                const auto difference =
                    grouped.unsqueeze(2) - grouped.unsqueeze(1);
                const auto within = ((difference * difference).sum(-1) <
                                     chunk.cutoff_sq)
                                        .view({-1})
                                        .index_select(0, chunk.pair_flat);
                edge_counts
                    .select(0, block.first_chunk + static_cast<std::int64_t>(c))
                    .copy_(within.sum());
                // 截断内为 0、截断外为 1，稳定排序后截断内的原子对按原顺序在前
                const auto outside = within.logical_not().to(torch::kUInt8);
                const auto order =
                    std::get<1>(torch::sort(outside, /*stable=*/true,
                                            /*dim=*/0, /*descending=*/false))
                        .narrow(0, 0, chunk.cap);
                edges_i.push_back(chunk.pair_i.index_select(0, order));
                edges_j.push_back(chunk.pair_j.index_select(0, order));
            }
        }
        const auto output =
            network
                .run_method("energy_forces", coordinate, block.species,
                            block.kind, torch::cat(edges_i),
                            torch::cat(edges_j), block.layout, block.batch,
                            block.fragments, false)
                .toTuple();
        const torch::NoGradGuard guard;
        results.narrow(0, 0, fragments)
            .index_copy_(0, block.fragment_ids,
                         output->elements()[0].toTensor());
        results.narrow(0, fragments, 3 * atoms)
            .view({atoms, 3})
            .index_copy_(0, block.atom_input, output->elements()[1].toTensor());
    }
}

auto MergedProteinInferencer::DisableGraph(const std::string &reason) -> void {
    use_graph = false;
    graph.reset();
    graph_note = reason;
    std::cerr << "MergedProteinInferencer: CUDA graph disabled (" << reason
              << "), running the network directly each step" << std::endl;
}

// 预热后把 Step 录成一张图；失败时返回 false，graph 为空，之后每步直接计算
auto MergedProteinInferencer::RecordGraph() -> bool {
#ifdef PROTEIN_CUDA_GRAPH
    graph.reset();
    const auto begin = std::chrono::steady_clock::now();
    auto state = std::make_unique<GraphState>();
    try {
        // 录制不能在默认 stream 上进行；预热也在同一条 stream 上，cuBLAS 等
        // 按 stream 惰性初始化的资源在录制前就已就绪
        const c10::StreamGuard stream_guard(
            at::cuda::getStreamFromPool(false, device.index()).unwrap());
        torch::cuda::synchronize(device.index());
        for (int warmup = 0; warmup < kGraphWarmup; ++warmup) { Step(); }
        torch::cuda::synchronize(device.index());
        state->graph.Begin(c10::cuda::current_device());
        try {
            Step();
        } catch (...) {
            // 结束已失效的录制，stream 才能恢复正常
            try {
                state->graph.capture_end();
            } catch (...) {}
            throw;
        }
        state->graph.capture_end();
        torch::cuda::synchronize(device.index());
        // 图的中间张量在自己的内存池里；预热留在缓存里的显存不再需要，还给
        // 驱动（旧图的池在 graph.reset() 时已释放）
        c10::cuda::CUDACachingAllocator::emptyCache();
    } catch (const std::exception &error) {
        const std::string what = ErrorSummary(error.what());
        // 先补做清理、销毁图，再把池与预热留下的缓存还给驱动，之后直接计算
        // 才能用上这部分显存
        state->graph.CleanUpFailedCapture();
        state.reset();
        c10::cuda::CUDACachingAllocator::emptyCache();
        DisableGraph("recording failed: " + what);
        return false;
    }
    graph = std::move(state);
    std::cout << "CUDA graph recorded: " << ElapsedSeconds(begin) << " s"
              << std::endl;
    return true;
#else
    DisableGraph("client built without CUDA headers");
    return false;
#endif
}

auto MergedProteinInferencer::Forward(const ModelInput &input) -> ModelOutput {
    const c10::DeviceGuard device_guard(device);
    if (!prepared || input.ptr != ptr_cache || input.kind != kind_cache ||
        input.z != z_cache) {
        throw std::runtime_error(
            "MergedProteinInferencer: input layout differs from Prepare");
    }
    if (input.positions.size() != 3 * z_cache.size()) {
        throw std::runtime_error(
            "MergedProteinInferencer: positions length does not match ptr");
    }
    // 坐标按输入顺序整体拷入；锁页内存异步拷入，本步取回结果时会等它完成，
    // 下一步才改写锁页缓冲
    std::memcpy(pinned_positions.data_ptr<double>(), input.positions.data(),
                input.positions.size() * sizeof(double));
    pinned_positions.mul_(unit::NANOMETER2ANGSTROM);
    positions.copy_(pinned_positions, true);

    // 首次请求时坐标才有效：按当前构型定边数上限、划分块、录图
    if (blocks.empty()) {
        Plan(CountWithin());
        if (use_graph) { RecordGraph(); }
    }
    for (;;) {
        if (graph) {
            graph->Replay();
        } else {
            Step();
        }
        // 边数异步拷出，能量与力同步拷出；同一 stream 上，后者完成时前者也已
        // 完成
        edge_counts_host.copy_(edge_counts, true);
        results_host.copy_(results);

        // 截断内的边数超过上限时，本步有边被截掉：扩大上限、重新划分与录图、
        // 重算
        const auto *counts = edge_counts_host.data_ptr<std::int64_t>();
        std::int64_t overflow = 0;
        std::int64_t worst = 0; // 超出上限最多的组：截断内的边数与上限
        std::int64_t worst_cap = 0;
        for (const auto &block : blocks) {
            for (std::size_t c = 0; c < block.chunks.size(); ++c) {
                const auto count =
                    counts[block.first_chunk + static_cast<std::int64_t>(c)];
                const auto cap = block.chunks[c].cap;
                if (count <= cap) { continue; }
                if (overflow == 0 || count - cap > worst - worst_cap) {
                    worst = count;
                    worst_cap = cap;
                }
                ++overflow;
            }
        }
        if (overflow == 0) { break; }
        std::cout << "MergedProteinInferencer: " << overflow << " of "
                  << chunk_count
                  << " fragment groups exceed their edge caps (worst: " << worst
                  << " edges within cutoff, cap " << worst_cap
                  << "), re-planning" << std::endl;
        Plan(CountWithin());
        if (use_graph && RecordGraph()) {
            std::cout << "CUDA graph re-recorded" << std::endl;
        }
    }

    ModelOutput output;
    output.energy.assign(input.kind.size(), 0.0);
    output.forces.assign(input.positions.size(), 0.0);
    const auto values = results_host.to(torch::kFloat64);
    const double *energy = values.data_ptr<double>();
    const double *forces = energy + input.kind.size();
    for (std::size_t frag = 0; frag < input.kind.size(); ++frag) {
        protein_infer::StoreFragment(input, static_cast<std::int64_t>(frag),
                                     energy[frag], forces + 3 * input.ptr[frag],
                                     output);
    }
    return output;
}

auto MergedProteinInferencer::PathNote() const -> std::string {
    const std::string network_note =
        "merged network (tile " + std::to_string(tile_size) + ", " +
        (max_edges > 0 ? "at most " + std::to_string(max_edges) +
                             " edges per block"
                       : "all fragments in one block") +
        ", edge cap +" + std::to_string(static_cast<int>(kEdgeMargin * 100)) +
        "%)";
    if (use_graph) {
        return network_note + ", CUDA graph recorded at the first request";
    }
    return network_note + ", run directly each step (" + graph_note + ")";
}
