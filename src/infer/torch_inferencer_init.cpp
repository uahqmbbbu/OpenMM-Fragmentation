#include <algorithm>
#include <cstring>

#include <c10/core/DeviceGuard.h>

#include "infer/torch_inferencer.h"

namespace {
auto ParsePrecision(const std::string &precision) -> torch::ScalarType {
    std::string key = precision;
    std::ranges::transform(key, key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (key == "fp32" || key == "float32") { return torch::kFloat32; }
    if (key == "fp64" || key == "float64") { return torch::kFloat64; }
    throw std::runtime_error(
        "Inferencer: precision must be fp32 or fp64, got " + precision);
}

auto ReadRMax(const torch::jit::script::Module &model) -> double {
    const c10::IValue attribute = model.attr("r_max");
    double value = 0.0;
    if (attribute.isTensor()) {
        const auto &tensor = attribute.toTensor();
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
        throw std::runtime_error("Inferencer: atomic_numbers is not a tensor");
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
    std::ranges::transform(key, key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (key == "mace") { return ModelKind::MACE; }
    if (key == "mace-les" || key == "mace_les" || key == "maceles") {
        return ModelKind::MACE_LES;
    }
    throw std::runtime_error("unknown model kind: " + name);
}

TorchInferencer::TorchInferencer(ModelKind kind_in,
                                 const std::string &model_path,
                                 const std::string &device_name,
                                 const std::string &precision,
                                 int batch_size_in)
    : kind(kind_in), device(device_name), dtype(ParsePrecision(precision)),
      batch_size(batch_size_in) {
    if (model_path.empty()) {
        throw std::runtime_error("Inferencer: model path is empty");
    }
    if (batch_size < 1) {
        throw std::runtime_error("Inferencer: batch must be >= 1");
    }

    // 以 device 为当前设备：多卡时 "cuda:1" 的推理与临时张量不落到 0 号卡
    const c10::DeviceGuard device_guard(device);
    try {
        // 直接载入到目标设备：GPU 上导出的模型也能在无 GPU 的机器上载入，
        // 多卡时不会先在 0 号卡上占一份
        model = torch::jit::load(model_path, device);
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

    r_max_sq = torch::full({}, r_max * r_max,
                           torch::TensorOptions().dtype(dtype).device(device));
    auto cpu_map = torch::empty({static_cast<std::int64_t>(z_map.size())},
                                torch::TensorOptions().dtype(torch::kInt64));
    std::memcpy(cpu_map.data_ptr<std::int64_t>(), z_map.data(),
                z_map.size() * sizeof(std::int64_t));
    z_map_device = cpu_map.to(device);
}

auto TorchInferencer::CheckInput(const ModelInput &input) const -> void {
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

auto TorchInferencer::BuildChunk(const ModelInput &input, std::int64_t begin,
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
                throw std::runtime_error("Inferencer: atomic number " +
                                         std::to_string(z) +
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

    chunk.pinned_pos =
        torch::empty({atoms, 3}, torch::TensorOptions()
                                     .device(torch::kCPU)
                                     .dtype(torch::kFloat64)
                                     .pinned_memory(device.is_cuda()));
    chunk.positions = torch::empty({atoms, 3}, float_options);
    return chunk;
}

auto TorchInferencer::Prepare(const ModelInput &input) -> void {
    const c10::DeviceGuard device_guard(device);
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
