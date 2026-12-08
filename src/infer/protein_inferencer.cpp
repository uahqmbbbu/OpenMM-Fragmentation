#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>
#include <utility>

#include <c10/core/DeviceGuard.h>

#include "infer/protein_inferencer.h"
#include "unit.h"

namespace {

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

auto ExpectedAtoms(int kind) -> std::int64_t {
    const auto amino = static_cast<Amino>(kind);
    if (amino == Amino::ACE_NME) { return kCapAtoms; }
    return kAminoResidueAtoms[static_cast<std::size_t>(kind)] + kCapAtoms;
}

} // namespace

ProteinInferencer::ProteinInferencer(std::string model_prefix_in,
                                     const std::string &device_name,
                                     const std::string &precision,
                                     int batch_size_in)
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
}

auto ProteinInferencer::LoadModel(Amino amino) -> std::unique_ptr<KindModel> {
    const std::string path =
        model_prefix + std::string(AminoName(amino)) + ".pt";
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

    if (amino == Amino::ACE_NME) {
        model->energy_scale = unit::HATREE2KJ;
        model->force_scale = unit::HATREE2KJ * unit::NANOMETER2ANGSTROM;
    } else {
        model->energy_scale = unit::EV2KJ;
        model->force_scale = unit::EV_ANGSTROM2KJ_NANOMETER;
    }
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
    if (chunk.atoms !=
        chunk.frag_atoms * static_cast<std::int64_t>(chunk.frags.size())) {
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

    chunk.pinned_pos = torch::empty({chunk.atoms, 3},
                                    torch::TensorOptions()
                                        .device(torch::kCPU)
                                        .dtype(torch::kFloat64)
                                        .pinned_memory(device.is_cuda()));
    chunk.positions = torch::empty(
        {chunk.atoms, 3}, torch::TensorOptions().dtype(dtype).device(device));
    return chunk;
}

auto ProteinInferencer::Prepare(const ModelInput &input) -> void {
    // 以 device 为当前设备：多卡时 "cuda:1" 的推理与临时张量不落到 0 号卡
    const c10::DeviceGuard device_guard(device);
    CheckInput(input);
    prepared = false;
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

    ptr_cache = input.ptr;
    kind_cache = input.kind;
    z_cache = input.z;
    prepared = true;
}

auto ProteinInferencer::RunChunk(Chunk &chunk, const ModelInput &input,
                                 ModelOutput &output) -> void {
    const auto &model = *models[static_cast<std::size_t>(chunk.kind)];

    auto *pinned = chunk.pinned_pos.data_ptr<double>();
    for (const auto frag : chunk.frags) {
        const auto count = 3 * (input.ptr[frag + 1] - input.ptr[frag]);
        std::memcpy(pinned, input.positions.data() + 3 * input.ptr[frag],
                    count * sizeof(double));
        pinned += count;
    }
    chunk.pinned_pos.mul_(unit::NANOMETER2ANGSTROM);
    chunk.positions.copy_(chunk.pinned_pos, true);

    // 邻居只在片段内部：按 [片段, 原子] 分组求片段内距离，显存与计算量
    // 随片段数线性增长。nonzero 按 (片段, i, j) 的行优先顺序给出原子对，
    // 与在整批距离矩阵上取同一片段的原子对顺序相同
    torch::Tensor idx_i;
    torch::Tensor idx_j;
    {
        const torch::NoGradGuard guard;
        const auto count = static_cast<std::int64_t>(chunk.frags.size());
        const auto grouped =
            chunk.positions.view({count, chunk.frag_atoms, 3});
        const auto difference = grouped.unsqueeze(2) - grouped.unsqueeze(1);
        const auto squared_distance = (difference * difference).sum(-1);
        const auto pairs =
            ((squared_distance < model.cutoff_sq) & chunk.pair_mask).nonzero();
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
    auto energy = outputs.at("energy_p")
                      .toTensor()
                      .detach()
                      .to(torch::kCPU, torch::kFloat64)
                      .contiguous()
                      .reshape({-1});
    auto forces = outputs.at("forces_p")
                      .toTensor()
                      .detach()
                      .to(torch::kCPU, torch::kFloat64)
                      .contiguous()
                      .reshape({-1});
    const auto count = static_cast<std::int64_t>(chunk.frags.size());
    if (energy.numel() != count || forces.numel() != chunk.atoms * 3) {
        throw std::runtime_error(
            "ProteinInferencer: model returned incorrect energy/force shapes");
    }
    energy.mul_(model.energy_scale);
    forces.mul_(model.force_scale);

    const double *energy_values = energy.data_ptr<double>();
    const double *force_values = forces.data_ptr<double>();
    for (std::int64_t local = 0; local < count; ++local) {
        const auto frag = chunk.frags[static_cast<std::size_t>(local)];
        output.energy[static_cast<std::size_t>(frag)] = energy_values[local];
        const auto values = 3 * (input.ptr[frag + 1] - input.ptr[frag]);
        std::copy_n(force_values, values,
                    output.forces.begin() + 3 * input.ptr[frag]);
        force_values += values;
    }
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
    for (auto &chunk : chunks) { RunChunk(chunk, input, output); }
    return output;
}
