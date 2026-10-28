#pragma once

#include <array>

#include "nonbonded/types.h"

namespace nonbonded {

using Mat3 = std::array<double, 9>;

struct Multipole {
    double charge{0.0};
    Vec3 dipole{};
    Mat3 quadrupole{};
};

struct MultipolePairResult {
    double energy{0.0};
    Vec3 force_i{};
    Vec3 torque_i{};
    Vec3 torque_j{};
};

auto ComputeMultipolePair(const Vec3 &r_ij, const Multipole &i,
                          const Multipole &j, double coupling)
    -> MultipolePairResult;

} // namespace nonbonded
