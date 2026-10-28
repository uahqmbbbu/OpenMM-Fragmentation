#include "nonbonded/induced_dipole.h"

#include <algorithm>
#include <cmath>

namespace nonbonded {

auto ComputeTholeDipolePair(const Vec3 &r_ij, const Vec3 &dipole_i,
                            const Vec3 &dipole_j, double damping_i,
                            double damping_j, double thole_i, double thole_j,
                            double coupling) -> PairResult {
    const double r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] +
                      r_ij[2] * r_ij[2];
    const double r = std::sqrt(r2);
    const double rinv = 1.0 / r;
    const double r2inv = rinv * rinv;
    const double damping = damping_i * damping_j;
    const double thole = std::min(thole_i, thole_j);
    const double scaled = damping == 0.0
                              ? 0.0
                              : thole * r2 * r / (damping * damping * damping);
    const double exponential = damping == 0.0 ? 0.0 : std::exp(-scaled);
    const double scale3 = 1.0 - exponential;
    const double scale5 = 1.0 - (1.0 + scaled) * exponential;

    const double a = scale3 * rinv * r2inv;
    const double b = 3.0 * scale5 * r2inv * r2inv * rinv;
    const double da = 3.0 * r2inv * r2inv *
                      (exponential * (1.0 + scaled) - 1.0);
    const double db = 3.0 * r2inv * r2inv * r2inv *
                      (-5.0 * scale5 +
                       3.0 * scaled * scaled * exponential);

    double dot = 0.0;
    double projection_i = 0.0;
    double projection_j = 0.0;
    for (int k = 0; k < 3; ++k) {
        dot += dipole_i[k] * dipole_j[k];
        projection_i += dipole_i[k] * r_ij[k];
        projection_j += dipole_j[k] * r_ij[k];
    }

    PairResult result;
    result.energy = coupling * (a * dot - b * projection_i * projection_j);
    for (int k = 0; k < 3; ++k) {
        const double gradient =
            da * dot * r_ij[k] * rinv -
            db * projection_i * projection_j * r_ij[k] * rinv -
            b * (projection_i * dipole_j[k] + projection_j * dipole_i[k]);
        result.force_i[k] = -coupling * gradient;
    }
    return result;
}

} // namespace nonbonded
