#pragma once
#ifndef INFERENCER_MACE_CHUNK_H_
#define INFERENCER_MACE_CHUNK_H_

// 一个前向 chunk 的不变量与复用缓冲. 由 MaceInferencer::Prepare 建立,
// 之后每步 Forward 复用. 本文件只被 mace.h 包含, 依赖 mace.h 已包含的头.
//
// 边缓冲首次前向时按实际边数分配, 之后不够才扩容; shifts / unit_shifts
// 恒零, 只在分配时清零一次.
struct MaceChunk {
    std::int64_t atom_begin{0}; // 在 MaceInput 里的起始原子
    std::int64_t atoms{0};
    std::int64_t edge_cap{0};

    torch::Tensor pinned_pos;  // CPU (pinned) f64 [atoms, 3]
    torch::Tensor positions;   // device, 推理 dtype, [atoms, 3]
    torch::Tensor cell;        // device, [chunk 结构数, 3, 3]
    torch::Tensor ptr;         // device, i64
    torch::Tensor batch;       // device, i64
    torch::Tensor node_attrs;  // device, one-hot
    torch::Tensor sys_mask;    // device, bool [atoms, atoms]: 同体系且非对角
    torch::Tensor eye3;        // device, 3x3 单位阵, 算 cell 用

    torch::Tensor edge_index;  // device, i64 [2, edge_cap]
    torch::Tensor shifts;      // device, [edge_cap, 3]
    torch::Tensor unit_shifts; // device, [edge_cap, 3]
};

#endif // INFERENCER_MACE_CHUNK_H_
