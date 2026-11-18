#pragma once

#include "ReferenceModAmoebaTypes.h"

namespace Modify::amoeba {

// 势函数本身：返回能量与 dE/dr
struct VdwTerm {
    double energy{0.0};
    double dEdR{0.0};
};
using VdwPotentialFunction = VdwTerm (*)(double r, double epsilon,
                                         double sigma);

// 按 AmoebaVdwForce::PotentialFunction 选择势函数
auto SelectVdwPotential(VdwPotential potential) -> VdwPotentialFunction;

// 单对 vdW，r_ij = r_i - r_j（取缩减位点坐标）；
// settings.kind 为 Taper 时按 OpenMM 截断并乘以 taper
auto ComputeVdwPair(const OpenMM::Vec3 &r_ij, double epsilon, double sigma,
                    VdwPotentialFunction potential, const VdwSettings &settings)
    -> PairResult;

} // namespace Modify::amoeba
