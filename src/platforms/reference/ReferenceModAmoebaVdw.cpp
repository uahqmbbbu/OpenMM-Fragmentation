// 移植自 OpenMM 的 AmoebaReferenceVdwForce::calculatePairIxn

#include "ReferenceModAmoebaVdw.h"

#include <cmath>

#include <openmm/OpenMMException.h>

namespace {
using Modify::amoeba::VdwTerm;

// AMOEBA buffered 14-7：delta = 0.07，gamma = 0.12
auto Buffered147(double r, double epsilon, double sigma) -> VdwTerm {
    constexpr double one_plus_delta_7 =
        1.07 * 1.07 * 1.07 * 1.07 * 1.07 * 1.07 * 1.07;
    const double rho = r / sigma;
    const double rho2 = rho * rho;
    const double rho6 = rho2 * rho2 * rho2;
    const double rho7 = rho6 * rho;
    const double rho_plus = rho + 0.07;
    const double rho_plus2 = rho_plus * rho_plus;
    const double rho_plus6 = rho_plus2 * rho_plus2 * rho_plus2;

    const double t1 = one_plus_delta_7 / (rho_plus6 * rho_plus);
    const double t2 = 1.12 / (rho7 + 0.12);
    const double dt1 = -7.0 * t1 / rho_plus;
    const double dt2 = -7.0 * t2 * rho6 / (rho7 + 0.12);
    return {.energy = epsilon * t1 * (t2 - 2.0),
            .dEdR = epsilon * (dt1 * (t2 - 2.0) + t1 * dt2) / sigma};
}

auto LennardJones(double r, double epsilon, double sigma) -> VdwTerm {
    const double pp1 = sigma / r;
    const double pp2 = pp1 * pp1;
    const double pp6 = pp2 * pp2 * pp2;
    const double pp12 = pp6 * pp6;
    return {.energy = 4.0 * epsilon * (pp12 - pp6),
            .dEdR = -24.0 * epsilon * (2.0 * pp12 - pp6) / r};
}
} // namespace

auto Modify::amoeba::SelectVdwPotential(VdwPotential potential)
    -> VdwPotentialFunction {
    switch (potential) {
    case VdwPotential::Buffered147:
        return Buffered147;
    case VdwPotential::LennardJones:
        return LennardJones;
    }
    throw OpenMM::OpenMMException("ModAmoeba: unknown vdW potential");
}

auto Modify::amoeba::ComputeVdwPair(const OpenMM::Vec3 &r_ij, double epsilon,
                                    double sigma,
                                    VdwPotentialFunction potential,
                                    const VdwSettings &settings) -> PairResult {
    const double r2 = r_ij.dot(r_ij);
    const bool taper = settings.kind == VdwKind::Taper;
    // OpenMM 的邻居表不含 r > cutoff 的对
    if (taper && r2 > settings.cutoff_sq) { return {}; }
    const double r = std::sqrt(r2);

    auto term = potential(r, epsilon, sigma);
    if (taper && r > settings.taper_cutoff) {
        const double d = r - settings.taper_cutoff;
        const double t =
            1.0 +
            d * d * d * (settings.c3 + d * (settings.c4 + d * settings.c5));
        const double dt = d * d *
                          (3.0 * settings.c3 +
                           d * (4.0 * settings.c4 + d * 5.0 * settings.c5));
        term.dEdR = term.energy * dt + term.dEdR * t;
        term.energy *= t;
    }

    PairResult result;
    result.energy = term.energy;
    result.force_i = r_ij * (-term.dEdR / r);
    result.force_j = -result.force_i;
    return result;
}
