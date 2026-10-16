#pragma once
#ifndef INFERENCER_MODEL_IO_H_
#define INFERENCER_MODEL_IO_H_

// 模型推理的输入输出, 与具体模型无关.
//   ptr[0] = 0, ptr[k+1] = ptr[k] + 第 k 个结构的原子数 (含帽氢)
//   z            原子序数, 长度 ptr.back()
//   positions    nm, 与通道一致, 长度 3 * ptr.back(), 交错 xyz
//   net_charge   每个结构一个净电荷, 实原子电荷之和;
//                帽氢的电荷记账方式待定, 等接入的模型确定
// 结构组成 (ptr, z, net_charge) 在准备阶段写死, 之后每步只覆盖 positions.
//
// energy  每个结构一个, kJ/mol
// forces  与 positions 同长同序, kJ/mol/nm, 含帽氢; 帽氢的力由 calculator 回传

#include <cstdint>
#include <vector>

struct ModelInput {
    std::vector<std::int64_t> ptr;
    std::vector<int> z;
    std::vector<double> positions;
    std::vector<double> net_charge;
};

struct ModelOutput {
    std::vector<double> energy;
    std::vector<double> forces;
};

#endif // INFERENCER_MODEL_IO_H_
