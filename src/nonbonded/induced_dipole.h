#pragma once

#include "nonbonded/types.h"

namespace nonbonded {

auto ComputeTholeDipolePair(const Vec3 &r_ij, const Vec3 &dipole_i,
                            const Vec3 &dipole_j, double damping_i,
                            double damping_j, double thole_i, double thole_j,
                            double coupling) -> PairResult;

} // namespace nonbonded
