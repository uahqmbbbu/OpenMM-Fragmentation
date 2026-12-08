#include <cctype>
#include <cstring>
#include <stdexcept>

#include <c10/core/DeviceGuard.h>

#include "infer/torch_inferencer.h"
#include "unit.h"

auto TorchInferencer::RunChunk(Chunk &chunk, const ModelInput &input,
                               ModelOutput &output) -> void {
    std::memcpy(chunk.pinned_pos.data_ptr<double>(),
                input.positions.data() + 3 * chunk.atom_begin,
                chunk.atoms * 3 * sizeof(double));
    chunk.pinned_pos.mul_(unit::NANOMETER2ANGSTROM);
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
            chunk.shifts =
                torch::zeros({chunk.edge_cap, 3}, chunk.positions.options());
            chunk.unit_shifts =
                torch::zeros({chunk.edge_cap, 3}, chunk.positions.options());
        }
        chunk.edge_index.narrow(1, 0, edge_count).copy_(indices.t());

        if (kind == ModelKind::MACE) {
            const auto max_coordinate = chunk.positions.abs().max();
            const auto cell_size = (max_coordinate + 1.0) * (5.0 * r_max);
            const auto count = chunk.cell.size(0);
            chunk.cell.copy_(
                (chunk.eye3 * cell_size).unsqueeze(0).expand({count, 3, 3}));
        }
    }

    const torch::Tensor positions = chunk.positions.detach();
    positions.requires_grad_(true);
    // c10::Dict 是引用语义，insert 为 const 成员，const 句柄仍可写入
    const c10::Dict<std::string, torch::Tensor> data;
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
    energy.mul_(unit::EV2KJ);
    forces.mul_(unit::EV_ANGSTROM2KJ_NANOMETER);

    const double *energy_values = energy.data_ptr<double>();
    const double *force_values = forces.data_ptr<double>();
    output.energy.insert(output.energy.end(), energy_values,
                         energy_values + count);
    output.forces.insert(output.forces.end(), force_values,
                         force_values + chunk.atoms * 3);
}

auto TorchInferencer::Forward(const ModelInput &input) -> ModelOutput {
    const c10::DeviceGuard device_guard(device);
    CheckInput(input);
    if (!prepared || input.ptr != ptr_cache || input.z != z_cache) {
        throw std::runtime_error(
            "Inferencer: input layout differs from Prepare");
    }
    ModelOutput output;
    output.energy.reserve(ptr_cache.size() - 1);
    output.forces.reserve(input.positions.size());
    for (auto &chunk : chunks) { RunChunk(chunk, input, output); }
    return output;
}
