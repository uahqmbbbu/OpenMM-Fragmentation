#pragma once
#ifndef FRAGCALCULATOR_TERM_H_
#define FRAGCALCULATOR_TERM_H_

// 能量项基类: calculator 的一步计算由若干彼此独立的项组成.
// Eval 返回本项带符号的能量贡献, 并把带符号的力累加进 acc
// (长度 3 * num_atoms, 由调用方清零); want_forces 为 false 时不碰 acc.
// 各实现只读坐标, 互不写对方的缓冲.

#include <cstddef>

class EnergyTerm {
  public:
    virtual ~EnergyTerm() = default;
    virtual auto Eval(const double *positions, bool want_forces, double *acc)
        -> double = 0;
};

inline auto AddVec3(double *acc, int atom, double x, double y, double z)
    -> void {
    const auto base = 3 * static_cast<std::size_t>(atom);
    acc[base] += x;
    acc[base + 1] += y;
    acc[base + 2] += z;
}

#endif // FRAGCALCULATOR_TERM_H_
