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
    OpenMM::Context *solute_context{nullptr};
    // 溶质 Context 中的 AmoebaMultipoleForce；getInducedDipoles() 不是
    // const 成员，只能保存非 const 指针
    OpenMM::AmoebaMultipoleForce *solute_multipole{nullptr};

    // vdW 恒不截断：溶质 Context 的 AmoebaVdwForce 须为 NoCutoff
    VdwPotential vdw_potential{VdwPotential::Buffered147};
    std::vector<MultipoleSite> multipole_sites;
    std::vector<VdwSite> vdw_sites;
    std::vector<Pair> pairs;
};

// 校验 ModAmoeba、full System 与溶质 Context，从溶质 Context 的 System 抽取
// 多极、vdW 参数及非键对
auto LoadSetup(const OpenMM::System &system, const ModAmoeba &force) -> Setup;

} // namespace Modify::amoeba
