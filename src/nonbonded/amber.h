#pragma once

#include "nonbonded/types.h"

namespace nonbonded {

auto ComputeCoulomb(const Vec3 &r_ij, double qq) -> PairResult;
auto ComputeCoulomb(const Vec3 &r_ij, double qq, double cutsq) -> PairResult;

auto ComputeVdwl(const Vec3 &r_ij, double lj1, double lj2, double lj3,
                 double lj4) -> PairResult;
auto ComputeVdwl(const Vec3 &r_ij, double lj1, double lj2, double lj3,
                 double lj4, double cutsq) -> PairResult;

} // namespace nonbonded
