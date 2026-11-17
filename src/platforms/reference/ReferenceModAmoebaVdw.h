#pragma once

#include "ReferenceModAmoebaTypes.h"

namespace Modify::amoeba {

// Buffered 14-7 vdW，r_ij = r_i - r_j（取缩减位点坐标），超出截断返回零
auto ComputeBuffered147(const OpenMM::Vec3 &r_ij, double epsilon, double sigma,
                        double cutoff_sq) -> PairResult;

} // namespace Modify::amoeba
