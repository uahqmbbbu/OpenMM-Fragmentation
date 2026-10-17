#pragma once

#include "unit.h"

// MaceLesInferencer 的每步前向: 校验组成, 覆盖坐标, 重算边, 前向.
// cell / pbc / head 在 Prepare 里写死, 这里不动.
// 本文件只被 mace_les_infer.h 包含, 依赖其已包含的头.

inline auto MaceLesInferencer::Forward(const ModelInput &input) -> ModelOutput {
    CheckInput(input);
    if (!prepared || input.ptr != ptr_cache || input.z != z_cache) {
        throw std::runtime_error(
            "MaceLesInferencer: input layout differs from Prepare; "
            "call Prepare again if the structure composition changed");
    }

    ModelOutput out;
    if (chunks.empty()) { return out; }
    out.energy.reserve(ptr_cache.size() - 1);
    out.forces.reserve(input.positions.size());
    for (auto &chunk : chunks) { RunChunk(chunk, input, out); }
    return out;
}

inline auto MaceLesInferencer::RunChunk(MaceLesChunk &chunk,
                                       const ModelInput &input,
                                       ModelOutput &out) -> void {
    // 坐标进自有缓冲, nm -> Å 在 host 侧完成, 再一次拷贝上 device.
    // 不动调用方的 ModelInput.
    std::memcpy(chunk.pinned_pos.data_ptr<double>(),
                input.positions.data() + 3 * chunk.atom_begin,
                static_cast<std::size_t>(chunk.atoms) * 3 * sizeof(double));
    chunk.pinned_pos.mul_(unit::NANOMETER2ANGSTROM);
    chunk.positions.copy_(chunk.pinned_pos, /*non_blocking=*/true);

    std::int64_t nedge;
    {
        // 边只用坐标的值, 不能把 N×N 距离卷进 autograd
        const torch::NoGradGuard guard;

        // shifts 保持 0: 碎片不做周期像, LES 另由 pbc=false 走实空间.
        auto diff = chunk.positions.unsqueeze(1) - chunk.positions.unsqueeze(0);
        auto rsq = (diff * diff).sum(-1);
        auto mask = (rsq < r_max_sq) & chunk.sys_mask;
        auto indices = mask.nonzero();
        nedge = indices.size(0);

        if (nedge > chunk.edge_cap) {
            chunk.edge_cap = nedge + nedge / 4 + 64;
            chunk.edge_index =
                torch::empty({2, chunk.edge_cap}, chunk.batch.options());
            chunk.shifts =
                torch::zeros({chunk.edge_cap, 3}, chunk.positions.options());
            chunk.unit_shifts =
                torch::zeros({chunk.edge_cap, 3}, chunk.positions.options());
        }
        chunk.edge_index.narrow(1, 0, nedge).copy_(indices.t());
    }
    // scripted MACE-LES 在 forward 里对 positions 求力, 叶子必须带 grad.
    // detach 出别名再挂 grad, 之后对 positions 的就地写不影响 autograd.
    const torch::Tensor positions = chunk.positions.detach();
    positions.requires_grad_(true);

    const c10::Dict<std::string, torch::Tensor> data;
    data.insert("ptr", chunk.ptr);
    data.insert("batch", chunk.batch);
    data.insert("positions", positions);
    data.insert("cell", chunk.cell);
    data.insert("node_attrs", chunk.node_attrs);
    data.insert("edge_index", chunk.edge_index.narrow(1, 0, nedge));
    data.insert("shifts", chunk.shifts.narrow(0, 0, nedge));
    data.insert("unit_shifts", chunk.unit_shifts.narrow(0, 0, nedge));
    data.insert("pbc", chunk.pbc);
    data.insert("head", chunk.head);

    // 只算能量和力. virial / stress 会把 cell 卷进位移, 碎片用不上.
    std::vector<c10::IValue> args;
    args.emplace_back(data);
    args.emplace_back(false); // training
    args.emplace_back(true);  // compute_force
    args.emplace_back(false); // compute_virials
    args.emplace_back(false); // compute_stress
    args.emplace_back(false); // compute_displacement
    args.emplace_back(false); // compute_hessian
    args.emplace_back(false); // compute_edge_forces
    args.emplace_back(false); // compute_atomic_stresses
    args.emplace_back(false); // lammps_mliap
    args.emplace_back(false); // compute_bec

    const auto outputs = model.forward(args).toGenericDict();
    torch::Tensor energy_t;
    torch::Tensor forces_t;
    try {
        energy_t = outputs.at("energy").toTensor();
        forces_t = outputs.at("forces").toTensor();
    } catch (const std::exception &) {
        throw std::runtime_error(
            "MaceLesInferencer: model output must contain energy and forces");
    }

    auto energy =
        energy_t.detach().to(torch::kCPU, torch::kFloat64).contiguous();
    auto forces =
        forces_t.detach().to(torch::kCPU, torch::kFloat64).contiguous();
    const auto nchunk = chunk.ptr.size(0) - 1;
    if (energy.numel() != nchunk) {
        throw std::runtime_error("MaceLesInferencer: energy count " +
                                 std::to_string(energy.numel()) +
                                 " != structures " + std::to_string(nchunk));
    }
    if (forces.dim() == 2 && forces.size(-1) != 3) {
        throw std::runtime_error(
            "MaceLesInferencer: forces must be shaped [n, 3]");
    }
    if (forces.numel() != chunk.atoms * 3) {
        throw std::runtime_error("MaceLesInferencer: force count " +
                                 std::to_string(forces.numel()) +
                                 " != 3 * atoms " +
                                 std::to_string(chunk.atoms * 3));
    }
    energy = energy.reshape({-1});
    forces = forces.reshape({-1});
    energy.mul_(unit::EV2KJ);
    forces.mul_(unit::EV_ANGSTROM2KJ_NANOMETER);

    const auto *e = energy.data_ptr<double>();
    const auto *f = forces.data_ptr<double>();
    out.energy.insert(out.energy.end(), e, e + nchunk);
    out.forces.insert(out.forces.end(), f, f + chunk.atoms * 3);
}
