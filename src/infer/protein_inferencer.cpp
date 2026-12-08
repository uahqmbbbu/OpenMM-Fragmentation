#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <torch/autograd.h>
#include <torch/cuda.h>

// CUDA Graph 需要 libtorch 的 CUDA 头文件（其中引用 CUDA runtime 的头文件），
// CMake 找到它们时才定义 PROTEIN_CUDA_GRAPH；否则 CUDA 设备上也走逐次调用
#ifdef PROTEIN_CUDA_GRAPH
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include "infer/protein_inferencer.h"
#include "unit.h"

namespace {

// 边数上限 = 截断内的边数 + 余量，余量取 kEdgeMargin 比例与 kEdgeSlack 条中
// 较大者，且不超过候选原子对总数（此时不可能溢出）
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

auto ParsePrecision(const std::string &precision) -> torch::ScalarType {
    std::string key = precision;
    std::ranges::transform(key, key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (key == "fp32" || key == "float32") { return torch::kFloat32; }
    if (key == "fp64" || key == "float64") { return torch::kFloat64; }
    throw std::runtime_error(
        "ProteinInferencer: precision must be fp32 or fp64, got " + precision);
}

// 模型的元素序号：H/C/N/O/S 依次为 0…4，其余元素不支持
auto SpeciesOf(int z) -> int {
    switch (z) {
    case 1: return 0;
    case 6: return 1;
    case 7: return 2;
    case 8: return 3;
    case 16: return 4;
    default: return -1;
    }
}

auto ReadScalar(const torch::jit::script::Module &module,
                const std::string &name) -> double {
    const c10::IValue attribute = module.attr(name);
    if (attribute.isTensor()) {
        const auto &tensor = attribute.toTensor();
        if (tensor.numel() != 1) {
            throw std::runtime_error(name + " must be a scalar");
        }
        return tensor.item<double>();
    }
    if (attribute.isDouble()) { return attribute.toDouble(); }
    if (attribute.isInt()) { return static_cast<double>(attribute.toInt()); }
    throw std::runtime_error(name + " has an unsupported type");
}

auto ReadElements(const torch::jit::script::Module &module)
    -> std::vector<int> {
    const c10::IValue attribute = module.attr("all_elements");
    if (!attribute.isTensor()) {
        throw std::runtime_error("all_elements is not a tensor");
    }
    const auto table = attribute.toTensor()
                           .detach()
                           .to(torch::kCPU, torch::kInt64)
                           .contiguous()
                           .reshape({-1});
    const auto *values = table.data_ptr<std::int64_t>();
    return {values, values + table.numel()};
}

// 模型在目录中的子目录名：与 Amino 名称相同，只有 ACE_NME 写作 ACE-NME
auto ModelSubdir(Amino amino) -> std::string {
    if (amino == Amino::ACE_NME) { return "ACE-NME"; }
    return std::string(AminoName(amino));
}

auto ExpectedAtoms(int kind) -> std::int64_t {
    const auto amino = static_cast<Amino>(kind);
    if (amino == Amino::ACE_NME) { return kCapAtoms; }
    return kAminoResidueAtoms[static_cast<std::size_t>(kind)] + kCapAtoms;
}

} // namespace

ProteinInferencer::ProteinInferencer(std::string model_prefix_in,
                                     const std::string &device_name,
                                     const std::string &precision,
                                     int batch_size_in, bool cuda_graph)
    : model_prefix(std::move(model_prefix_in)), device(device_name),
      dtype(ParsePrecision(precision)), batch_size(batch_size_in) {
    if (model_prefix.empty()) {
        throw std::runtime_error("ProteinInferencer: model prefix is empty");
    }
    if (batch_size < 1) {
        throw std::runtime_error("ProteinInferencer: batch must be >= 1");
    }
    // 关闭 TorchScript 图优化（进程级设置）。默认的剖析执行器对每个模型要做
    // 数次剖析与融合编译，每个模型预热十余秒，片段的边数随坐标变化时还会
    // 重新特化；HotPP 模型关闭优化后的稳态耗时与优化后相同
    torch::jit::setGraphExecutorOptimize(false);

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

auto ProteinInferencer::LoadModel(Amino amino) -> std::unique_ptr<KindModel> {
    const std::string path =
        model_prefix + "/" + ModelSubdir(amino) + "/lammps-infer.pt";
    auto model = std::make_unique<KindModel>();
    try {
        // 直接载入到目标设备：GPU 上导出的模型也能在无 GPU 的机器上载入，
        // 多卡时不会先在 0 号卡上占一份
        model->module = torch::jit::load(path, device);
        model->cutoff = ReadScalar(model->module, "cutoff");
        model->elements = ReadElements(model->module);
    } catch (const std::exception &error) {
        throw std::runtime_error("ProteinInferencer: failed to load " + path +
                                 " (" + error.what() + ")");
    }
    if (!(model->cutoff > 0.0)) {
        throw std::runtime_error("ProteinInferencer: cutoff of " + path +
                                 " must be positive");
    }
    model->module.to(device, dtype);
    model->module.eval();
    model->cutoff_sq =
        torch::full({}, model->cutoff * model->cutoff,
                    torch::TensorOptions().dtype(dtype).device(device));
    return model;
}

auto ProteinInferencer::CheckInput(const ModelInput &input) const -> void {
    if (input.ptr.empty() || input.ptr.front() != 0) {
        throw std::runtime_error("ProteinInferencer: ptr must start at 0");
    }
    if (input.kind.size() + 1 != input.ptr.size()) {
        throw std::runtime_error(
            "ProteinInferencer: kind length does not match ptr");
    }
    if (static_cast<std::int64_t>(input.z.size()) != input.ptr.back()) {
        throw std::runtime_error(
            "ProteinInferencer: z length does not match ptr");
    }
    if (static_cast<std::int64_t>(input.positions.size()) !=
        input.ptr.back() * 3) {
        throw std::runtime_error(
            "ProteinInferencer: positions length does not match ptr");
    }
    for (std::size_t frag = 0; frag < input.kind.size(); ++frag) {
        const int kind = input.kind[frag];
        if (kind < 0 || static_cast<std::size_t>(kind) >= kAminoCount) {
            throw std::runtime_error(
                "ProteinInferencer: fragment " + std::to_string(frag) +
                " has unknown kind " + std::to_string(kind));
        }
        // 原子数与类别不符说明片段不是蛋白分块的结果（例如核酸片段）
        const auto atoms = input.ptr[frag + 1] - input.ptr[frag];
        if (atoms != ExpectedAtoms(kind)) {
            throw std::runtime_error(
                "ProteinInferencer: fragment " + std::to_string(frag) +
                " of kind " + std::string(AminoName(static_cast<Amino>(kind))) +
                " has " + std::to_string(atoms) + " atoms, expected " +
                std::to_string(ExpectedAtoms(kind)));
        }
    }
}

auto ProteinInferencer::BuildChunk(const ModelInput &input, int kind,
                                   std::vector<std::int64_t> frags) -> Chunk {
    const auto &model = *models[static_cast<std::size_t>(kind)];
    Chunk chunk;
    chunk.kind = kind;
    chunk.frags = std::move(frags);

    std::vector<std::int64_t> species;
    std::vector<std::int64_t> batch;
    for (std::size_t local = 0; local < chunk.frags.size(); ++local) {
        const auto frag = chunk.frags[local];
        for (auto atom = input.ptr[frag]; atom < input.ptr[frag + 1]; ++atom) {
            const int z = input.z[atom];
            const int index = SpeciesOf(z);
            if (index < 0 || std::ranges::find(model.elements, z) ==
                                 model.elements.end()) {
                throw std::runtime_error(
                    "ProteinInferencer: atomic number " + std::to_string(z) +
                    " is not in the " +
                    std::string(AminoName(static_cast<Amino>(kind))) +
                    " model");
            }
            species.push_back(index);
            batch.push_back(static_cast<std::int64_t>(local));
        }
    }
    chunk.atoms = static_cast<std::int64_t>(species.size());
    // CheckInput 已保证同类片段的原子数相同
    chunk.frag_atoms = ExpectedAtoms(kind);
    const auto count = static_cast<std::int64_t>(chunk.frags.size());
    if (chunk.atoms != chunk.frag_atoms * count) {
        throw std::runtime_error(
            "ProteinInferencer: fragments of one kind differ in size");
    }

    const auto int_options =
        torch::TensorOptions().dtype(torch::kInt64).device(device);
    const auto bool_options =
        torch::TensorOptions().dtype(torch::kBool).device(device);
    chunk.species = torch::tensor(species, int_options);
    chunk.batch = torch::tensor(batch, int_options);
    chunk.pair_mask = ~torch::eye(chunk.frag_atoms, bool_options);

    if (use_graph) {
        const auto n = chunk.frag_atoms;
        std::vector<std::int64_t> pair_flat;
        std::vector<std::int64_t> pair_i;
        std::vector<std::int64_t> pair_j;
        const auto pairs = static_cast<std::size_t>(count * n * (n - 1));
        pair_flat.reserve(pairs);
        pair_i.reserve(pairs);
        pair_j.reserve(pairs);
        for (std::int64_t frag = 0; frag < count; ++frag) {
            for (std::int64_t i = 0; i < n; ++i) {
                for (std::int64_t j = 0; j < n; ++j) {
                    if (i == j) { continue; }
                    pair_flat.push_back((frag * n + i) * n + j);
                    pair_i.push_back(frag * n + i);
                    pair_j.push_back(frag * n + j);
                }
            }
        }
        chunk.pair_flat = torch::tensor(pair_flat, int_options);
        chunk.pair_i = torch::tensor(pair_i, int_options);
        chunk.pair_j = torch::tensor(pair_j, int_options);
    }
    return chunk;
}

auto ProteinInferencer::Prepare(const ModelInput &input) -> void {
    // 以 device 为当前设备：多卡时 "cuda:1" 的推理与临时张量不落到 0 号卡
    const c10::DeviceGuard device_guard(device);
    CheckInput(input);
    prepared = false;
    graph.reset();
    chunks.clear();
    kind_counts.fill(0);

    std::array<std::vector<std::int64_t>, kAminoCount> by_kind;
    for (std::size_t frag = 0; frag < input.kind.size(); ++frag) {
        by_kind[static_cast<std::size_t>(input.kind[frag])].push_back(
            static_cast<std::int64_t>(frag));
    }

    r_max = 0.0;
    for (std::size_t kind = 0; kind < kAminoCount; ++kind) {
        const auto &frags = by_kind[kind];
        kind_counts[kind] = static_cast<std::int64_t>(frags.size());
        if (frags.empty()) { continue; }
        if (!models[kind]) { models[kind] = LoadModel(static_cast<Amino>(kind)); }
        r_max = std::max(r_max, models[kind]->cutoff);

        for (std::size_t begin = 0; begin < frags.size();
             begin += static_cast<std::size_t>(batch_size)) {
            const auto end = std::min(
                begin + static_cast<std::size_t>(batch_size), frags.size());
            chunks.push_back(BuildChunk(
                input, static_cast<int>(kind),
                {frags.begin() + static_cast<std::ptrdiff_t>(begin),
                 frags.begin() + static_cast<std::ptrdiff_t>(end)}));
        }
    }

    // 全部批的坐标打包在一起，每步一次拷入；各批取其中一段
    std::int64_t atoms = 0;
    std::int64_t results_size = 0;
    for (auto &chunk : chunks) {
        chunk.atom_offset = atoms;
        chunk.result_offset = results_size;
        atoms += chunk.atoms;
        results_size += static_cast<std::int64_t>(chunk.frags.size()) +
                        3 * chunk.atoms;
    }
    pinned_positions = torch::empty({atoms, 3},
                                    torch::TensorOptions()
                                        .device(torch::kCPU)
                                        .dtype(torch::kFloat64)
                                        .pinned_memory(device.is_cuda()));
    positions = torch::empty(
        {atoms, 3}, torch::TensorOptions().dtype(dtype).device(device));
    for (auto &chunk : chunks) {
        chunk.positions = positions.narrow(0, chunk.atom_offset, chunk.atoms);
    }

    if (use_graph) {
        const auto host = torch::TensorOptions()
                              .device(torch::kCPU)
                              .pinned_memory(true);
        results = torch::empty(
            {results_size}, torch::TensorOptions().dtype(dtype).device(device));
        results_host = torch::empty({results_size}, host.dtype(dtype));
        const auto chunk_count = static_cast<std::int64_t>(chunks.size());
        edge_counts = torch::zeros(
            {chunk_count},
            torch::TensorOptions().dtype(torch::kInt64).device(device));
        edge_counts_host = torch::empty({chunk_count}, host.dtype(torch::kInt64));
        for (auto &chunk : chunks) { chunk.edge_cap = 0; }
    }

    ptr_cache = input.ptr;
    kind_cache = input.kind;
    z_cache = input.z;
    prepared = true;
}

auto ProteinInferencer::LoadPositions(const ModelInput &input) -> void {
    auto *pinned = pinned_positions.data_ptr<double>();
    for (const auto &chunk : chunks) {
        for (const auto frag : chunk.frags) {
            const auto count = 3 * (input.ptr[frag + 1] - input.ptr[frag]);
            std::memcpy(pinned, input.positions.data() + 3 * input.ptr[frag],
                        count * sizeof(double));
            pinned += count;
        }
    }
    pinned_positions.mul_(unit::NANOMETER2ANGSTROM);
    // 锁页内存异步拷入；每步结束时取回结果的拷贝会等它完成，下一步才改写
    // 锁页缓冲
    positions.copy_(pinned_positions, true);
}

// 片段内截断半径内的原子对：[片段, i, j]，不含 i == j
auto ProteinInferencer::PairsWithin(const Chunk &chunk) const -> torch::Tensor {
    const auto &model = *models[static_cast<std::size_t>(chunk.kind)];
    const auto count = static_cast<std::int64_t>(chunk.frags.size());
    const auto grouped = chunk.positions.view({count, chunk.frag_atoms, 3});
    const auto difference = grouped.unsqueeze(2) - grouped.unsqueeze(1);
    const auto squared_distance = (difference * difference).sum(-1);
    return (squared_distance < model.cutoff_sq) & chunk.pair_mask;
}

auto ProteinInferencer::StoreChunk(const Chunk &chunk, const ModelInput &input,
                                   const double *energy, const double *forces,
                                   ModelOutput &output) const -> void {
    for (std::size_t local = 0; local < chunk.frags.size(); ++local) {
        const auto frag = chunk.frags[local];
        output.energy[static_cast<std::size_t>(frag)] =
            energy[local] * unit::EV2KJ;
        const auto values = 3 * (input.ptr[frag + 1] - input.ptr[frag]);
        std::ranges::transform(
            forces, forces + values, output.forces.begin() + 3 * input.ptr[frag],
            [](double f) { return f * unit::EV_ANGSTROM2KJ_NANOMETER; });
        forces += values;
    }
}

// 逐次调用路径：边只取截断内的原子对，调用模型自带的 forward
auto ProteinInferencer::RunChunk(Chunk &chunk, const ModelInput &input,
                                 ModelOutput &output) -> void {
    // 邻居只在片段内部：按 [片段, 原子] 分组求片段内距离，显存与计算量
    // 随片段数线性增长。nonzero 按 (片段, i, j) 的行优先顺序给出原子对，
    // 与在整批距离矩阵上取同一片段的原子对顺序相同
    torch::Tensor idx_i;
    torch::Tensor idx_j;
    {
        const torch::NoGradGuard guard;
        const auto pairs = PairsWithin(chunk).nonzero();
        const auto offset = pairs.select(1, 0) * chunk.frag_atoms;
        idx_i = (offset + pairs.select(1, 1)).contiguous();
        idx_j = (offset + pairs.select(1, 2)).contiguous();
    }

    // 模型会对 coordinate 调用 requires_grad_，传入脱离的叶子张量，
    // 下一次 copy_ 才不会写到需要梯度的叶子上
    const torch::Tensor coordinate = chunk.positions.detach();
    coordinate.requires_grad_(true);
    // c10::Dict 是引用语义，insert 为 const 成员，const 句柄仍可写入
    const c10::Dict<std::string, torch::Tensor> data;
    data.insert("coordinate", coordinate);
    data.insert("atomic_number", chunk.species);
    data.insert("idx_i", idx_i);
    data.insert("idx_j", idx_j);
    data.insert("ghost_neigh", idx_j);
    data.insert("batch", chunk.batch);
    const c10::List<std::string> properties({"energy", "forces"});

    auto &module = models[static_cast<std::size_t>(chunk.kind)]->module;
    const auto outputs =
        module.forward({data, properties, false}).toGenericDict();
    const auto energy = outputs.at("energy_p")
                            .toTensor()
                            .detach()
                            .to(torch::kCPU, torch::kFloat64)
                            .contiguous()
                            .reshape({-1});
    const auto forces = outputs.at("forces_p")
                            .toTensor()
                            .detach()
                            .to(torch::kCPU, torch::kFloat64)
                            .contiguous()
                            .reshape({-1});
    if (energy.numel() != static_cast<std::int64_t>(chunk.frags.size()) ||
        forces.numel() != chunk.atoms * 3) {
        throw std::runtime_error(
            "ProteinInferencer: model returned incorrect energy/force shapes");
    }
    StoreChunk(chunk, input, energy.data_ptr<double>(),
               forces.data_ptr<double>(), output);
}

// CUDA Graph 路径中每步的全部计算，录图前的预热与录制都调用它。只用固定
// 形状的运算，不把任何值取回 CPU：
//   - 建边：截断内的原子对稳定排序到前面，取前 edge_cap 个，空位由截断外的
//     原子对补齐；截断内的边数写进 edge_counts，与结果一起取回
//   - 不调用模型的 forward（其中按片段求和会把片段数取回 CPU），改为
//     calculate 取原子能量，自己按片段求和，对总和求坐标梯度得力
auto ProteinInferencer::GraphBody() -> void {
    for (std::size_t index = 0; index < chunks.size(); ++index) {
        const auto &chunk = chunks[index];
        torch::Tensor idx_i;
        torch::Tensor idx_j;
        {
            const torch::NoGradGuard guard;
            const auto within =
                PairsWithin(chunk).view({-1}).index_select(0, chunk.pair_flat);
            edge_counts.select(0, static_cast<std::int64_t>(index))
                .copy_(within.sum());
            // 截断内为 0、截断外为 1，稳定排序后截断内的原子对按原顺序在前
            const auto order =
                std::get<1>(torch::sort(within.logical_not().to(torch::kUInt8),
                                        /*stable=*/true, /*dim=*/0,
                                        /*descending=*/false))
                    .narrow(0, 0, chunk.edge_cap);
            idx_i = chunk.pair_i.index_select(0, order);
            idx_j = chunk.pair_j.index_select(0, order);
        }

        const torch::Tensor coordinate = chunk.positions.detach();
        coordinate.requires_grad_(true);
        const c10::Dict<std::string, torch::Tensor> data;
        data.insert("coordinate", coordinate);
        data.insert("atomic_number", chunk.species);
        data.insert("idx_i", idx_i);
        data.insert("idx_j", idx_j);
        data.insert("ghost_neigh", idx_j);
        data.insert("batch", chunk.batch);

        auto &module = models[static_cast<std::size_t>(chunk.kind)]->module;
        const auto site_energy = module.run_method("calculate", data)
                                     .toGenericDict()
                                     .at("site_energy")
                                     .toTensor();
        const auto count = static_cast<std::int64_t>(chunk.frags.size());
        const auto energy =
            torch::zeros({count}, site_energy.options())
                .index_add_(0, chunk.batch, site_energy.reshape({-1}));
        const auto gradient =
            torch::autograd::grad({site_energy.sum()}, {coordinate})[0];

        const torch::NoGradGuard guard;
        results.narrow(0, chunk.result_offset, count).copy_(energy);
        results.narrow(0, chunk.result_offset + count, 3 * chunk.atoms)
            .copy_(gradient.neg().reshape({-1}));
    }
}

#ifdef PROTEIN_CUDA_GRAPH
namespace {

// 错误信息的一行摘要：一般取首行；TorchScript 解释器的错误首行只是固定的
// 提示，取其后第一行形如 "RuntimeError: ..." 的原因（末尾常是 CUDA 的
// 调试提示，不能取末行）
auto ErrorSummary(const std::string &what) -> std::string {
    std::istringstream lines(what);
    std::string first;
    std::getline(lines, first);
    if (!first.starts_with("The following operation failed in the TorchScript")) {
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

struct ProteinInferencer::GraphState {
    RecordingGraph graph;
    // 在当前 stream 上 replay
    auto Replay() -> void { graph.replay(); }
};
#else
// 不带 CUDA 头文件编译时 use_graph 恒为 false，不会创建
struct ProteinInferencer::GraphState {
    auto Replay() -> void {}
};
#endif

ProteinInferencer::~ProteinInferencer() = default;

auto ProteinInferencer::DisableGraph(const std::string &reason) -> void {
    use_graph = false;
    graph.reset();
    graph_note = reason;
    std::cerr << "ProteinInferencer: CUDA graph disabled (" << reason
              << "), falling back to one call per chunk" << std::endl;
}

// 预热后把 GraphBody 录成一张图；失败时返回 false，graph 为空
auto ProteinInferencer::RecordGraph() -> bool {
#ifdef PROTEIN_CUDA_GRAPH
    graph.reset();
    auto state = std::make_unique<GraphState>();
    try {
        // 录制不能在默认 stream 上进行；预热也在同一条 stream 上，cuBLAS 等
        // 按 stream 惰性初始化的资源在录制前就已就绪
        const c10::StreamGuard stream_guard(
            at::cuda::getStreamFromPool(false, device.index()).unwrap());
        torch::cuda::synchronize(device.index());
        for (int warmup = 0; warmup < kGraphWarmup; ++warmup) { GraphBody(); }
        torch::cuda::synchronize(device.index());
        state->graph.Begin(c10::cuda::current_device());
        try {
            GraphBody();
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
        // 先补做清理、销毁图，再把池与预热留下的缓存还给驱动，逐次调用路径
        // 才能用上这部分显存
        state->graph.CleanUpFailedCapture();
        state.reset();
        c10::cuda::CUDACachingAllocator::emptyCache();
        DisableGraph("recording failed: " + what);
        return false;
    }
    graph = std::move(state);
    return true;
#else
    DisableGraph("client built without CUDA headers");
    return false;
#endif
}

// 首次 Forward 时调用（坐标此时才有效）：按当前构型实测各批截断内的边数，
// 加余量作为上限，再录图
auto ProteinInferencer::SetupGraph() -> bool {
    std::vector<std::int64_t> within_counts;
    {
        const torch::NoGradGuard guard;
        for (const auto &chunk : chunks) {
            within_counts.push_back(PairsWithin(chunk).sum().item<std::int64_t>());
        }
    }
    std::int64_t within_total = 0;
    std::int64_t cap_total = 0;
    for (std::size_t index = 0; index < chunks.size(); ++index) {
        auto &chunk = chunks[index];
        chunk.edge_cap = EdgeCap(within_counts[index], chunk.pair_flat.numel());
        within_total += within_counts[index];
        cap_total += chunk.edge_cap;
    }
    const auto begin = std::chrono::steady_clock::now();
    if (!RecordGraph()) { return false; }
    std::cout << "CUDA graph recorded: " << chunks.size() << " chunks, "
              << within_total << " edges within cutoff, " << cap_total
              << " edges per step, "
              << std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - begin)
                     .count()
              << " s" << std::endl;
    return true;
}

// CUDA Graph 路径的一步；录图失败时返回 false，由调用方改走逐次调用路径
auto ProteinInferencer::RunGraph(const ModelInput &input, ModelOutput &output)
    -> bool {
    if (!graph && !SetupGraph()) { return false; }
    for (;;) {
        graph->Replay();
        // 边数异步拷出，能量与力同步拷出；同一 stream 上，后者完成时前者也已
        // 完成
        edge_counts_host.copy_(edge_counts, true);
        results_host.copy_(results);

        // 截断内的边数超过上限时，本步有边被截掉：扩大上限、重新录图、重算
        const auto *counts = edge_counts_host.data_ptr<std::int64_t>();
        bool overflow = false;
        for (std::size_t index = 0; index < chunks.size(); ++index) {
            auto &chunk = chunks[index];
            if (counts[index] <= chunk.edge_cap) { continue; }
            const auto cap = EdgeCap(counts[index], chunk.pair_flat.numel());
            std::cout << "ProteinInferencer: "
                      << AminoName(static_cast<Amino>(chunk.kind))
                      << " chunk has " << counts[index]
                      << " edges within cutoff, edge cap " << chunk.edge_cap
                      << " -> " << cap << ", re-recording the CUDA graph"
                      << std::endl;
            chunk.edge_cap = cap;
            overflow = true;
        }
        if (!overflow) { break; }
        const auto begin = std::chrono::steady_clock::now();
        if (!RecordGraph()) { return false; }
        std::int64_t cap_total = 0;
        for (const auto &chunk : chunks) { cap_total += chunk.edge_cap; }
        std::cout << "CUDA graph re-recorded: " << cap_total
                  << " edges per step, "
                  << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - begin)
                         .count()
                  << " s" << std::endl;
    }

    const auto values = results_host.to(torch::kFloat64);
    const double *data = values.data_ptr<double>();
    for (const auto &chunk : chunks) {
        const double *energy = data + chunk.result_offset;
        StoreChunk(chunk, input, energy,
                   energy + static_cast<std::int64_t>(chunk.frags.size()),
                   output);
    }
    return true;
}

auto ProteinInferencer::Forward(const ModelInput &input) -> ModelOutput {
    const c10::DeviceGuard device_guard(device);
    if (!prepared || input.ptr != ptr_cache || input.kind != kind_cache ||
        input.z != z_cache) {
        throw std::runtime_error(
            "ProteinInferencer: input layout differs from Prepare");
    }
    if (input.positions.size() != 3 * z_cache.size()) {
        throw std::runtime_error(
            "ProteinInferencer: positions length does not match ptr");
    }
    ModelOutput output;
    output.energy.assign(input.kind.size(), 0.0);
    output.forces.assign(input.positions.size(), 0.0);
    LoadPositions(input);
    if (use_graph && RunGraph(input, output)) { return output; }
    for (auto &chunk : chunks) { RunChunk(chunk, input, output); }
    return output;
}

auto ProteinInferencer::PathNote() const -> std::string {
    if (use_graph) {
        return "CUDA graph (recorded at the first request, edge cap +" +
               std::to_string(static_cast<int>(kEdgeMargin * 100)) + "%)";
    }
    return "one call per chunk (" + graph_note + ")";
}
