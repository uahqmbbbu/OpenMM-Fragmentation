#pragma once

#include <cstdint>

#include "nonbonded/types.h"

namespace nonbonded {

enum class NonbondedMethod : std::uint8_t {
    NoCutoff = 0,
    CutoffNonPeriodic = 1,
    CutoffPeriodic = 2,
    Ewald = 3,
    PME = 4,
    LJPME = 5
};

auto ComputeCoulomb(const Vec3 &r_ij, double qq) -> PairResult;
auto ComputeCoulomb(const Vec3 &r_ij, double qq, double cutsq) -> PairResult;

auto ComputeVdwl(const Vec3 &r_ij, double lj1, double lj2, double lj3,
                 double lj4) -> PairResult;
auto ComputeVdwl(const Vec3 &r_ij, double lj1, double lj2, double lj3,
                 double lj4, double cutsq) -> PairResult;

auto ComputePairAll(const Vec3 &r_ij, double qq, double lj1, double lj2,
                    double lj3, double lj4, double cutsq_coul,
                    double cutsq_vdwl) -> PairResult;
auto ComputePairCutoff(const Vec3 &r_ij, double qq, double lj1, double lj2,
                       double lj3, double lj4, double cutsq_coul,
                       double cutsq_vdwl) -> PairResult;
auto ComputePairEwaldPme(const Vec3 &r_ij, double qq, double lj1, double lj2,
                         double lj3, double lj4, double cutsq_coul,
                         double cutsq_vdwl) -> PairResult;
} // namespace nonbonded
