#pragma once

#include <openmm/Vec3.h>

#include "platforms/common/ModAmoebaSetup.h"

// ReferenceModAmoebaKernel 内部每步使用的数据结构；
// 与平台无关的粒子参数见 platforms/common/ModAmoebaSetup.h
namespace Modify::amoeba {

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
    // 对方永久多极在本粒子处的场 G（含库仑常数，kJ/mol/(e nm)），与诱导
    // 偶极无关；perm–ind 能量为 -(mu_i·field_i + mu_j·field_j) / 2
    OpenMM::Vec3 field_i{};
    OpenMM::Vec3 field_j{};
};

struct DipoleFieldPair {
    OpenMM::Vec3 field_i{};
    OpenMM::Vec3 field_j{};
};

struct InducedDipolePairForce {
    OpenMM::Vec3 force_i{};
    OpenMM::Vec3 force_j{};
};

} // namespace Modify::amoeba
