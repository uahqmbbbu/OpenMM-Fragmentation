#pragma once

// MaceLesInferencer 的准备阶段: 切 chunk, 建每块的不变量与缓冲.
// 本文件只被 mace_les_infer.h 包含, 依赖其已包含的头.

inline auto MaceLesInferencer::Prepare(const ModelInput &input) -> void {
    CheckInput(input);
    chunks.clear();
    const auto nstruct = static_cast<std::int64_t>(input.ptr.size()) - 1;
    for (std::int64_t begin = 0; begin < nstruct; begin += batch_size) {
        const std::int64_t end = std::min(begin + batch_size, nstruct);
        chunks.push_back(BuildChunk(input, begin, end));
    }
    ptr_cache = input.ptr;
    z_cache = input.z;
    prepared = true;
}

inline auto MaceLesInferencer::BuildChunk(const ModelInput &input,
                                          std::int64_t begin, std::int64_t end)
    -> MaceLesChunk {
    MaceLesChunk chunk;
    const std::int64_t nchunk = end - begin;
    const std::int64_t atom0 = input.ptr[static_cast<std::size_t>(begin)];
    const std::int64_t natoms =
        input.ptr[static_cast<std::size_t>(end)] - atom0;
    if (nchunk <= 0 || natoms <= 0) {
        throw std::runtime_error("MaceLesInferencer: empty structure in batch");
    }
    chunk.atom_begin = atom0;
    chunk.atoms = natoms;

    std::vector<std::int64_t> z64(static_cast<std::size_t>(natoms));
    std::vector<std::int64_t> batch64(static_cast<std::size_t>(natoms));
    std::vector<std::int64_t> ptr64(static_cast<std::size_t>(nchunk) + 1);
    for (std::int64_t k = 0; k <= nchunk; ++k) {
        ptr64[static_cast<std::size_t>(k)] =
            input.ptr[static_cast<std::size_t>(begin + k)] - atom0;
    }
    for (std::int64_t k = 0; k < nchunk; ++k) {
        const auto from = ptr64[static_cast<std::size_t>(k)];
        const auto to = ptr64[static_cast<std::size_t>(k + 1)];
        std::fill(batch64.begin() + from, batch64.begin() + to, k);
        for (std::int64_t a = from; a < to; ++a) {
            const int z = input.z[static_cast<std::size_t>(atom0 + a)];
            if (z < 0 || static_cast<std::size_t>(z) >= z_map.size() ||
                z_map[static_cast<std::size_t>(z)] < 0) {
                throw std::runtime_error("MaceLesInferencer: atomic number " +
                                         std::to_string(z) +
                                         " is not in the model");
            }
            z64[static_cast<std::size_t>(a)] = z;
        }
    }

    const auto int_opt =
        torch::TensorOptions().dtype(torch::kInt64).device(device);
    const auto float_opt = torch::TensorOptions().dtype(dtype).device(device);
    const auto bool_opt =
        torch::TensorOptions().dtype(torch::kBool).device(device);
    chunk.batch = torch::tensor(batch64, int_opt);
    chunk.ptr = torch::tensor(ptr64, int_opt);
    // 见 mace_les_infer.h: 第 0 维是结构数*3, 内容无所谓, pbc=false 时模型清零.
    chunk.cell = torch::zeros({nchunk * 3, 3}, float_opt);
    chunk.pbc = torch::zeros({nchunk, 3}, bool_opt);
    chunk.head = torch::zeros({nchunk}, int_opt);
    // 单原子碎片没有边; 先放空缓冲, 避免 nedge==0 时 narrow 未定义张量.
    chunk.edge_index = torch::empty({2, 0}, int_opt);
    chunk.shifts = torch::zeros({0, 3}, float_opt);
    chunk.unit_shifts = torch::zeros({0, 3}, float_opt);

    auto z_dev = torch::tensor(z64, int_opt);
    auto classes = z_map_device.index_select(0, z_dev);
    chunk.node_attrs = torch::zeros({natoms, num_classes}, float_opt);
    chunk.node_attrs.scatter_(1, classes.unsqueeze(1), 1.0);

    // 同体系且非对角的掩码: 每步的边 = (rsq < r_max^2) & sys_mask
    auto same = chunk.batch.unsqueeze(1).eq(chunk.batch.unsqueeze(0));
    auto eye = torch::eye(natoms, bool_opt);
    chunk.sys_mask = same & (~eye);

    // CPU-only 的 libtorch 不支持 pinned memory, 退回普通页内存
    const bool pin = device.is_cuda();
    chunk.pinned_pos = torch::empty({natoms, 3}, torch::TensorOptions()
                                                     .device(torch::kCPU)
                                                     .dtype(torch::kFloat64)
                                                     .pinned_memory(pin));
    chunk.positions = torch::empty({natoms, 3}, float_opt);
    return chunk;
}
