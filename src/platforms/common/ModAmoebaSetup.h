#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <openmm/System.h>

#include "ModAmoeba.h"

namespace OpenMM {
class AmoebaMultipoleForce;
class Context;
} // namespace OpenMM

namespace Modify::amoeba {

// ---- 粒子参数（初始化后不变） ----
struct Multipole {
    double charge{0.0};
    std::array<double, 3> dipole{};
    std::array<double, 9> quadrupole{};
};

// 局部坐标系下的多极矩及定义该坐标系的轴原子
struct MultipoleSite {
    Multipole local;
    int axis_type{5};
    int atom_z{-1};
    int atom_x{-1};
    int atom_y{-1};
    double thole{0.0};
    double damping_factor{0.0};
    double polarity{0.0}; // nm^3
};

// vdW 作用位点沿 parent→particle 方向缩减
struct VdwSite {
    int parent{-1};
    double reduction{0.0};
};

// vdW 势函数，对应 AmoebaVdwForce::PotentialFunction
enum class VdwPotential : std::uint8_t {
    Buffered147,  // E = ε (1.07/(ρ+0.07))^7 (1.12/(ρ^7+0.12) - 2)，ρ = r/σ
    LennardJones, // E = 4ε ((σ/r)^12 - (σ/r)^6)
};

// AMOEBA 对 1-5 原子对的永久–永久静电缩放（OpenMM 固定取值，不可设置）
constexpr double MSCALE_15 = 0.8;

// 非键对及其组合后的 vdW 参数。mscale 为永久–永久静电的缩放：S 中的原子对
// 一般不在溶质的共价关系表里（取 1），但相邻片段的连接处可能出现 1-5 原子对
// （如 X-PRO 的 X 与 PRO 的 CD），溶质 Context 对其取 MSCALE_15，E_LR 须一致
// 才能与 -E_sol 对消。p/d/u scale 对 S 中允许出现的原子对都为 1
struct Pair {
    int i{-1};
    int j{-1};
    double sigma{0.0};
    double epsilon{0.0};
    double mscale{1.0};
};

template <typename ForceType>
auto FindForce(const OpenMM::System &system) -> const ForceType * {
    for (int i = 0; i < system.getNumForces(); ++i) {
        if (const auto *force =
                dynamic_cast<const ForceType *>(&system.getForce(i))) {
            return force;
        }
    }
    return nullptr;
}

// E_LR 诱导偶极的求法，跟随溶质 Context 的 AmoebaMultipoleForce：
//   - Direct：nu = alpha G / kc，诱导偶极之间不相互作用；
//   - Mutual：nu = alpha (G + T nu) / kc 迭代到自洽，G 只含 S 中的原子对，
//     偶极耦合 T 含溶质的全部原子对（完整溶质的极化矩阵）。
// 收敛判据与 OpenMM 一致：Jacobi 修正量 alpha (G + T nu) / kc - nu 的 RMS
// （Debye）小于 target_epsilon；超过 max_iterations 仍未收敛则报错
struct Polarization {
    bool mutual{false};
    double target_epsilon{0.0}; // Debye
    int max_iterations{0};
};

// e nm → Debye，与 OpenMM AMOEBA 的收敛判据单位一致
constexpr double DEBYE_PER_E_NM = 48.033324;

// ModAmoeba 与平台无关的初始化结果，Reference 与 CUDA Kernel 共用
struct Setup {
    int N{0};
    std::vector<int> solute_to_full;
    OpenMM::Context *solute_context{nullptr};

    // vdW 恒不截断：溶质 Context 的 AmoebaVdwForce 须为 NoCutoff
    VdwPotential vdw_potential{VdwPotential::Buffered147};
    Polarization polarization;
    std::vector<MultipoleSite> multipole_sites;
    std::vector<VdwSite> vdw_sites;
    std::vector<Pair> pairs;
};

// 校验 ModAmoeba、full System 与溶质 Context，从溶质 Context 的 System 抽取
// 多极、vdW 参数及非键对
auto LoadSetup(const OpenMM::System &system, const ModAmoeba &force) -> Setup;

} // namespace Modify::amoeba
