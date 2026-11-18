#pragma once

#include <array>
#include <vector>

#include <openmm/System.h>

#include "ModAmoeba.h"

namespace OpenMM {
class AmoebaMultipoleForce;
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
};

// vdW 作用位点沿 parent→particle 方向缩减
struct VdwSite {
    int parent{-1};
    double reduction{0.0};
};

// 非键对及其组合后的 vdW 参数
struct Pair {
    int i{-1};
    int j{-1};
    double sigma{0.0};
    double epsilon{0.0};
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

// ModAmoeba 与平台无关的初始化结果，Reference 与 CUDA Kernel 共用
struct Setup {
    int N{0};
    std::vector<int> solute_to_full;
    // getInducedDipoles() 不是 const 成员，只能保存非 const 指针
    OpenMM::AmoebaMultipoleForce *full_multipole{nullptr};
    int full_multipole_index{-1};
    double vdw_cutoff_sq{0.0};

    std::vector<MultipoleSite> multipole_sites;
    std::vector<VdwSite> vdw_sites;
    std::vector<Pair> pairs;
};

// 校验 ModAmoeba 与 full System，抽取溶质的多极、vdW 参数及非键对
auto LoadSetup(const OpenMM::System &system, const ModAmoeba &force) -> Setup;

} // namespace Modify::amoeba
