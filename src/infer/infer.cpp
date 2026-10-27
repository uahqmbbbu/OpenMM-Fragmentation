#include "infer/infer.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>

namespace {

constexpr double kNanometerToAngstrom = 10.0;
constexpr double kEvToKjPerMol = 96.4853321233100184;
constexpr double kEvAngstromToKjNm = kEvToKjPerMol * kNanometerToAngstrom;

auto ParsePrecision(const std::string &precision) -> torch::ScalarType {
    std::string key = precision;
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (key == "fp32" || key == "float32") { return torch::kFloat32; }
    if (key == "fp64" || key == "float64") { return torch::kFloat64; }
    throw std::runtime_error("Inferencer: precision must be fp32 or fp64, got " +
                             precision);
}

auto ReadRMax(const torch::jit::script::Module &model) -> double {
    const c10::IValue attribute = model.attr("r_max");
    double value = 0.0;
    if (attribute.isTensor()) {
        const auto tensor = attribute.toTensor();
        if (tensor.numel() != 1) {
            throw std::runtime_error("Inferencer: r_max must be a scalar");
        }
        value = tensor.item<double>();
    } else if (attribute.isDouble()) {
        value = attribute.toDouble();
    } else if (attribute.isInt()) {
        value = static_cast<double>(attribute.toInt());
    } else {
        throw std::runtime_error("Inferencer: r_max has an unsupported type");
    }
    if (!(value > 0.0)) {
        throw std::runtime_error("Inferencer: r_max must be positive");
    }
    return value;
}

auto ReadAtomicNumbers(const torch::jit::script::Module &model)
    -> torch::Tensor {
    const c10::IValue attribute = model.attr("atomic_numbers");
    if (!attribute.isTensor()) {
        throw std::runtime_error(
            "Inferencer: atomic_numbers is not a tensor");
    }
    const auto table = attribute.toTensor()
                           .detach()
                           .to(torch::kCPU)
                           .to(torch::kInt64)
                           .contiguous();
    if (table.dim() != 1 || table.numel() <= 0) {
        throw std::runtime_error(
            "Inferencer: atomic_numbers must be a non-empty 1-D tensor");
    }
    return table;
}

} // namespace

auto ParseModelKind(const std::string &name) -> ModelKind {
    std::string key = name;
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (key == "mace") { return ModelKind::MACE; }
    if (key == "mace-les" || key == "mace_les" || key == "maceles") {
        return ModelKind::MACE_LES;
    }
    throw std::runtime_error("unknown model kind: " + name);
}

Inferencer::Inferencer(ModelKind kind_in, const std::string &model_path,
                       const std::string &device_name,
                       const std::string &precision, int batch_size_in)
    : kind(kind_in), device(device_name), dtype(ParsePrecision(precision)),
      batch_size(batch_size_in) {
    if (model_path.empty()) {
        throw std::runtime_error("Inferencer: model path is empty");
    }
    if (batch_size < 1) {
        throw std::runtime_error("Inferencer: batch must be >= 1");
    }

    try {
        model = torch::jit::load(model_path);
    } catch (const c10::Error &error) {
        throw std::runtime_error("Inferencer: failed to load " + model_path +
                                 " (" + error.what() + ")");
    }
    model.to(device, dtype);
    model.eval();

    try {
        r_max = ReadRMax(model);
        const auto table = ReadAtomicNumbers(model);
        constexpr std::int64_t max_z = 118;
        z_map.assign(max_z + 1, -1);
        const auto accessor = table.accessor<std::int64_t, 1>();
        for (std::int64_t index = 0; index < table.numel(); ++index) {
            const auto z = accessor[index];
            if (z < 0 || z > max_z) {
                throw std::runtime_error(
                    "Inferencer: atomic number out of range: " +
                    std::to_string(z));
            }
            z_map[static_cast<std::size_t>(z)] = index;
        }
        num_classes = table.numel();
    } catch (const c10::Error &error) {
        throw std::runtime_error(
            "Inferencer: model has no valid r_max/atomic_numbers (" +
            std::string(error.what()) + ")");
    }

    r_max_sq = torch::full(
        {}, r_max * r_max,
        torch::TensorOptions().dtype(dtype).device(device));
    auto cpu_map = torch::empty(
        {static_cast<std::int64_t>(z_map.size())},
        torch::TensorOptions().dtype(torch::kInt64));
    std::memcpy(cpu_map.data_ptr<std::int64_t>(), z_map.data(),
                z_map.size() * sizeof(std::int64_t));
    z_map_device = cpu_map.to(device);
}

auto Inferencer::CheckInput(const ModelInput &input) const -> void {
    if (input.ptr.empty() || input.ptr.front() != 0) {
        throw std::runtime_error("Inferencer: ptr must start at 0");
    }
    if (static_cast<std::int64_t>(input.z.size()) != input.ptr.back()) {
        throw std::runtime_error("Inferencer: z length does not match ptr");
    }
    if (static_cast<std::int64_t>(input.positions.size()) !=
        input.ptr.back() * 3) {
        throw std::runtime_error(
            "Inferencer: positions length does not match ptr");
    }
    for (std::size_t index = 1; index < input.ptr.size(); ++index) {
        if (input.ptr[index] < input.ptr[index - 1]) {
            throw std::runtime_error("Inferencer: ptr is not monotonic");
        }
    }
}

auto Inferencer::BuildChunk(const ModelInput &input, std::int64_t begin,
                            std::int64_t end) -> Chunk {
    Chunk chunk;
    const std::int64_t count = end - begin;
    const std::int64_t atom0 = input.ptr[begin];
    const std::int64_t atoms = input.ptr[end] - atom0;
    if (count <= 0 || atoms <= 0) {
        throw std::runtime_error("Inferencer: empty structure in batch");
    }
    chunk.atom_begin = atom0;
    chunk.atoms = atoms;

    std::vector<std::int64_t> z64(atoms);
    std::vector<std::int64_t> batch64(atoms);
    std::vector<std::int64_t> ptr64(count + 1);
    for (std::int64_t index = 0; index <= count; ++index) {
        ptr64[index] = input.ptr[begin + index] - atom0;
    }
    for (std::int64_t structure = 0; structure < count; ++structure) {
        const auto from = ptr64[structure];
        const auto to = ptr64[structure + 1];
        std::fill(batch64.begin() + from, batch64.begin() + to, structure);
        for (std::int64_t atom = from; atom < to; ++atom) {
            const int z = input.z[atom0 + atom];
            if (z < 0 || static_cast<std::size_t>(z) >= z_map.size() ||
                z_map[z] < 0) {
                throw std::runtime_error(
                    "Inferencer: atomic number " + std::to_string(z) +
                    " is not in the model");
            }
            z64[atom] = z;
        }
    }

    const auto int_options =
        torch::TensorOptions().dtype(torch::kInt64).device(device);
    const auto float_options =
        torch::TensorOptions().dtype(dtype).device(device);
    const auto bool_options =
        torch::TensorOptions().dtype(torch::kBool).device(device);
    chunk.batch = torch::tensor(batch64, int_options);
    chunk.ptr = torch::tensor(ptr64, int_options);
    chunk.eye3 = torch::eye(3, float_options);
    if (kind == ModelKind::MACE) {
        chunk.cell = torch::empty({count, 3, 3}, float_options);
    } else {
        chunk.cell = torch::zeros({count * 3, 3}, float_options);
        chunk.pbc = torch::zeros({count, 3}, bool_options);
        chunk.head = torch::zeros({count}, int_options);
    }

    const auto z_device = torch::tensor(z64, int_options);
    const auto classes = z_map_device.index_select(0, z_device);
    chunk.node_attrs = torch::zeros({atoms, num_classes}, float_options);
    chunk.node_attrs.scatter_(1, classes.unsqueeze(1), 1.0);

    const auto same = chunk.batch.unsqueeze(1).eq(chunk.batch.unsqueeze(0));
    const auto eye = torch::eye(atoms, bool_options);
    chunk.sys_mask = same & (~eye);
    chunk.edge_index = torch::empty({2, 0}, int_options);
    chunk.shifts = torch::zeros({0, 3}, float_options);
    chunk.unit_shifts = torch::zeros({0, 3}, float_options);

    chunk.pinned_pos = torch::empty(
        {atoms, 3}, torch::TensorOptions()
                        .device(torch::kCPU)
                        .dtype(torch::kFloat64)
                        .pinned_memory(device.is_cuda()));
    chunk.positions = torch::empty({atoms, 3}, float_options);
    return chunk;
}

auto Inferencer::Prepare(const ModelInput &input) -> void {
    CheckInput(input);
    chunks.clear();
    const auto count = static_cast<std::int64_t>(input.ptr.size()) - 1;
    for (std::int64_t begin = 0; begin < count; begin += batch_size) {
        const std::int64_t end = std::min(begin + batch_size, count);
        chunks.push_back(BuildChunk(input, begin, end));
    }
    ptr_cache = input.ptr;
    z_cache = input.z;
    prepared = true;
}

auto Inferencer::RunChunk(Chunk &chunk, const ModelInput &input,
                          ModelOutput &output) -> void {
    std::memcpy(chunk.pinned_pos.data_ptr<double>(),
                input.positions.data() + 3 * chunk.atom_begin,
                chunk.atoms * 3 * sizeof(double));
    chunk.pinned_pos.mul_(kNanometerToAngstrom);
    chunk.positions.copy_(chunk.pinned_pos, true);

    std::int64_t edge_count = 0;
    {
        const torch::NoGradGuard guard;
        const auto difference =
            chunk.positions.unsqueeze(1) - chunk.positions.unsqueeze(0);
        const auto squared_distance = (difference * difference).sum(-1);
        const auto mask = (squared_distance < r_max_sq) & chunk.sys_mask;
        const auto indices = mask.nonzero();
        edge_count = indices.size(0);

        if (edge_count > chunk.edge_cap) {
            chunk.edge_cap = edge_count + edge_count / 4 + 64;
            chunk.edge_index =
                torch::empty({2, chunk.edge_cap}, chunk.batch.options());
            chunk.shifts = torch::zeros({chunk.edge_cap, 3},
                                        chunk.positions.options());
            chunk.unit_shifts = torch::zeros({chunk.edge_cap, 3},
                                             chunk.positions.options());
        }
        chunk.edge_index.narrow(1, 0, edge_count).copy_(indices.t());

        if (kind == ModelKind::MACE) {
            const auto max_coordinate = chunk.positions.abs().max();
            const auto cell_size = (max_coordinate + 1.0) * (5.0 * r_max);
            const auto count = chunk.cell.size(0);
            chunk.cell.copy_((chunk.eye3 * cell_size)
                                 .unsqueeze(0)
                                 .expand({count, 3, 3}));
        }
    }

    const torch::Tensor positions = chunk.positions.detach();
    positions.requires_grad_(true);
    c10::Dict<std::string, torch::Tensor> data;
    data.insert("ptr", chunk.ptr);
    data.insert("batch", chunk.batch);
    data.insert("positions", positions);
    data.insert("cell", chunk.cell);
    data.insert("node_attrs", chunk.node_attrs);
    data.insert("edge_index", chunk.edge_index.narrow(1, 0, edge_count));
    data.insert("shifts", chunk.shifts.narrow(0, 0, edge_count));
    data.insert("unit_shifts", chunk.unit_shifts.narrow(0, 0, edge_count));

    std::vector<c10::IValue> arguments;
    if (kind == ModelKind::MACE_LES) {
        data.insert("pbc", chunk.pbc);
        data.insert("head", chunk.head);
    }
    arguments.emplace_back(data);
    if (kind == ModelKind::MACE_LES) {
        arguments.emplace_back(false);
        arguments.emplace_back(true);
        arguments.emplace_back(false);
        arguments.emplace_back(false);
        arguments.emplace_back(false);
        arguments.emplace_back(false);
        arguments.emplace_back(false);
        arguments.emplace_back(false);
        arguments.emplace_back(false);
        arguments.emplace_back(false);
    }

    const auto outputs = model.forward(arguments).toGenericDict();
    auto energy = outputs.at("energy")
                      .toTensor()
                      .detach()
                      .to(torch::kCPU, torch::kFloat64)
                      .contiguous()
                      .reshape({-1});
    auto forces = outputs.at("forces")
                      .toTensor()
                      .detach()
                      .to(torch::kCPU, torch::kFloat64)
                      .contiguous()
                      .reshape({-1});
    const auto count = chunk.ptr.size(0) - 1;
    if (energy.numel() != count || forces.numel() != chunk.atoms * 3) {
        throw std::runtime_error(
            "Inferencer: model returned incorrect energy/force shapes");
    }
    energy.mul_(kEvToKjPerMol);
    forces.mul_(kEvAngstromToKjNm);

    const double *energy_values = energy.data_ptr<double>();
    const double *force_values = forces.data_ptr<double>();
    output.energy.insert(output.energy.end(), energy_values,
                         energy_values + count);
    output.forces.insert(output.forces.end(), force_values,
                         force_values + chunk.atoms * 3);
}

auto Inferencer::Forward(const ModelInput &input) -> ModelOutput {
    CheckInput(input);
    if (!prepared || input.ptr != ptr_cache || input.z != z_cache) {
        throw std::runtime_error("Inferencer: input layout differs from Prepare");
    }
    ModelOutput output;
    output.energy.reserve(ptr_cache.size() - 1);
    output.forces.reserve(input.positions.size());
    for (auto &chunk : chunks) { RunChunk(chunk, input, output); }
    return output;
}
