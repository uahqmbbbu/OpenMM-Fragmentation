#include "nonbonded/buffered_vdw.h"

#include <cmath>

namespace nonbonded {
constexpr double t1_coeff = 1.07 * 1.07 * 1.07 * 1.07 * 1.07 * 1.07 * 1.07;

auto ComputeBuffered147(const Vec3 &r_ij, double epsilon, double sigma)
    -> PairResult {
    const double r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
    const double r = std::sqrt(r2);

    const double rho = r / sigma;
    const double rho2 = rho * rho;
    const double rho6 = rho2 * rho2 * rho2;
    const double rho7 = rho6 * rho;
    const double rho_plus = rho + 0.07;
    const double rho_plus2 = rho_plus * rho_plus;
    const double rho_plus6 = rho_plus2 * rho_plus2 * rho_plus2;

    const double t1 = 1.07 * 1.07 * 1.07 * 1.07 * 1.07 * 1.07 * 1.07 /
                      (rho_plus6 * rho_plus);
    const double t2 = 1.12 / (rho7 + 0.12);
    const double dt1 = -7.0 * t1 / rho_plus;
    const double dt2 = -7.0 * t2 * rho6 / (rho7 + 0.12);

    PairResult result;
    result.energy = epsilon * t1 * (t2 - 2.0);
    const double force_scale = -epsilon * rho * (dt1 * (t2 - 2.0) + t1 * dt2);
    for (int k = 0; k < 3; ++k) {
        result.force_i[k] = force_scale * r_ij[k] / r2;
        result.force_j[k] = -force_scale * r_ij[k] / r2;
    }
    return result;
}

auto ComputeBuffered147(const Vec3 &r_ij, double epsilon, double sigma,
                        double cutsq) -> PairResult {
    const double r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
    if (r2 > cutsq) { return {}; }
    return ComputeBuffered147(r_ij, epsilon, sigma);
}

} // namespace nonbonded
