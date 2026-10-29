#include <cmath>

#include "nonbonded/amber.h"

namespace nonbonded {

auto ComputeCoulomb(const Vec3 &r_ij, double qq) -> PairResult {
    const double r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];

    PairResult result;
    result.energy = qq / std::sqrt(r2);
    const double force_scale = result.energy / r2;
    for (int k = 0; k < 3; ++k) {
        result.force_i[k] = force_scale * r_ij[k];
        result.force_j[k] = -force_scale * r_ij[k];
    }
    return result;
}

auto ComputeCoulomb(const Vec3 &r_ij, double qq, double cutsq) -> PairResult {
    const double r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
    if (r2 > cutsq) { return {}; }
    return ComputeCoulomb(r_ij, qq);
}

auto ComputeVdwl(const Vec3 &r_ij, double lj1, double lj2, double lj3,
                 double lj4) -> PairResult {
    const double r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
    const double r2inv = 1.0 / r2;
    const double r6inv = r2inv * r2inv * r2inv;

    PairResult result;
    result.energy = r6inv * (lj3 * r6inv - lj4);
    const double force_scale = r6inv * (lj1 * r6inv - lj2);
    for (int k = 0; k < 3; ++k) {
        result.force_i[k] = force_scale * r_ij[k] / r2;
        result.force_j[k] = -force_scale * r_ij[k] / r2;
    }
    return result;
}

auto ComputeVdwl(const Vec3 &r_ij, double lj1, double lj2, double lj3,
                 double lj4, double cutsq) -> PairResult {
    const double r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
    if (r2 > cutsq) { return {}; }
    return ComputeVdwl(r_ij, lj1, lj2, lj3, lj4);
}

auto ComputePairAll(const Vec3 &r_ij, double qq, double lj1, double lj2,
                    double lj3, double lj4, double /*cutsq_coul*/,
                    double /*cutsq_vdwl*/) -> PairResult {
    PairResult result;
    result += ComputeCoulomb(r_ij, qq);
    result += ComputeVdwl(r_ij, lj1, lj2, lj3, lj4);
    return result;
}

auto ComputePairCutoff(const Vec3 &r_ij, double qq, double lj1, double lj2,
                       double lj3, double lj4, double cutsq_coul,
                       double cutsq_vdwl) -> PairResult {
    PairResult result;
    result += ComputeCoulomb(r_ij, qq, cutsq_coul);
    result += ComputeVdwl(r_ij, lj1, lj2, lj3, lj4, cutsq_vdwl);
    return result;
}

auto ComputePairEwaldPme(const Vec3 &r_ij, double qq, double lj1, double lj2,
                         double lj3, double lj4, double /*cutsq_coul*/,
                         double cutsq_vdwl) -> PairResult {
    PairResult result;
    result += ComputeCoulomb(r_ij, qq);
    result += ComputeVdwl(r_ij, lj1, lj2, lj3, lj4, cutsq_vdwl);
    return result;
}
} // namespace nonbonded
