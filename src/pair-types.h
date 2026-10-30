#pragma once

#include <array>

namespace nonbonded {

using Vec3 = std::array<double, 3>;

struct PairResult {
    double energy{0.0};
    Vec3 force_i{};
    Vec3 force_j{};

    auto operator+=(const PairResult &other) -> PairResult & {
        energy += other.energy;
        for (int k = 0; k < 3; ++k) {
            force_i[k] += other.force_i[k];
            force_j[k] += other.force_j[k];
        }
        return *this;
    }
};

} // namespace nonbonded
