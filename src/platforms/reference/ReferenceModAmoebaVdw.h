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

// 单对 vdW，r_ij = r_i - r_j（取缩减位点坐标），不截断
auto ComputeVdwPair(const OpenMM::Vec3 &r_ij, double epsilon, double sigma,
                    VdwPotentialFunction potential) -> PairResult;

} // namespace Modify::amoeba
