#pragma once
#ifndef INFERENCER_MACE_IO_H_
#define INFERENCER_MACE_IO_H_

//   ptr[0] = 0, ptr[k+1] = ptr[k] + 第 k 个结构的原子数 (含帽氢)
//   z            原子序数, 长度 ptr.back()
//   positions    nm, 与通道一致, 长度 3 * ptr.back(), 交错 xyz
// 结构组成 (ptr, z) 在准备阶段写死, 之后每步只覆盖 positions.
//
// energy  每个结构一个, kJ/mol
// forces  与 positions 同长同序, kJ/mol/nm, 含帽氢; 帽氢的力由 calculator 回传

#include <cstdint>
#include <vector>

struct MaceInput {
    std::vector<std::int64_t> ptr;
    std::vector<int> z;
    std::vector<double> positions;
};

struct MaceOutput {
    std::vector<double> energy;
    std::vector<double> forces;
};

#endif // INFERENCER_MACE_IO_H_
