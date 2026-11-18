#pragma once

#include <cstdint>
#include <vector>

#include <openmm/System.h>

#include "ModNonbonded.h"

namespace Modify::amber {

// 库仑项的形式，由溶质 NonbondedForce 的 NonbondedMethod 决定
enum class CoulombKind : std::uint8_t {
    Plain,         // 完整 1/r：NoCutoff，以及 Ewald/PME/LJPME 下的真实原子对
    ReactionField, // CutoffNonPeriodic/CutoffPeriodic：截断内 reaction field
};

// LJ 项的形式
enum class VdwKind : std::uint8_t {
    Plain,  // 不截断：NoCutoff、LJPME
    Cutoff, // 截断内计算，useSwitchingFunction 时乘以 OpenMM 的切换函数
};

// 非键对及组合后的参数；lj1 = 48 ε σ^12, lj2 = 24 ε σ^6,
// lj3 = 4 ε σ^12, lj4 = 4 ε σ^6
struct Pair {
    int i{-1};
    int j{-1};
    double qq{0.0};
    double lj1{0.0};
    double lj2{0.0};
    double lj3{0.0};
    double lj4{0.0};
};

// ModNonbonded 与平台无关的初始化结果，Reference 与 CUDA Kernel 共用。
// 截断、切换函数与 reaction field 参数均取自 long-range System
// （--solute-system）的 NonbondedForce。它与 ModMM 扣除用的溶质 System 是不同
// 的文件，二者设置一致只靠 prepare_system.py 从同一 inp 生成来保证，这里不校验。
struct Setup {
    int N{0};
    std::vector<int> solute_to_full;

    CoulombKind coulomb{CoulombKind::Plain};
    VdwKind vdw{VdwKind::Plain};
    double cutoff{0.0};
    double cutoff_sq{0.0};
    bool use_switch{false};
    double switch_distance{0.0};
    // reaction field：E = qq (1/r + krf r^2 - crf)
    double krf{0.0};
    double crf{0.0};

    std::vector<Pair> pairs;
};

// 校验 ModNonbonded 与 full System，抽取溶质的非键参数及截断设置
auto LoadSetup(const OpenMM::System &system, const ModNonbonded &force)
    -> Setup;

} // namespace Modify::amber
