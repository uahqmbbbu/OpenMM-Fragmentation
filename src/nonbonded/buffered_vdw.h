#pragma once

#include "nonbonded/types.h"

namespace nonbonded {

auto ComputeBuffered147(const Vec3 &r_ij, double epsilon, double sigma)
    -> PairResult;

auto ComputeBuffered147(const Vec3 &r_ij, double epsilon, double sigma,
                        double cutsq) -> PairResult;
} // namespace nonbonded
