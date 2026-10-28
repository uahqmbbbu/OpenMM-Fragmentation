#pragma once

#include <array>

namespace nonbonded {

using Vec3 = std::array<double, 3>;

struct PairResult {
    double energy{0.0};
    Vec3 force_i{};
    Vec3 force_j{};
};

} // namespace nonbonded
