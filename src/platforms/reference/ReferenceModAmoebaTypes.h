#pragma once

#include <array>

#include <openmm/System.h>
#include <openmm/Vec3.h>

// ReferenceModAmoebaKernel 内部使用的数据结构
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

// ---- 每步更新的实验室坐标系数据 ----
struct LabMultipole {
    OpenMM::Vec3 position{};
    Multipole multipole;
    OpenMM::Vec3 induced_dipole{};
    double thole{0.0};
    double damping_factor{0.0};
};

// ---- 单对计算结果 ----
struct PairResult {
    double energy{0.0};
    OpenMM::Vec3 force_i{};
    OpenMM::Vec3 force_j{};
};

struct MultipolePairResult {
    double energy{0.0};
    OpenMM::Vec3 force_i{};
    OpenMM::Vec3 force_j{};
    OpenMM::Vec3 torque_i{};
    OpenMM::Vec3 torque_j{};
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

} // namespace Modify::amoeba
