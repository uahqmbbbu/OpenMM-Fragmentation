#include "ReferenceModNonbondedKernel.h"

#include <algorithm>
#include <cmath>

#include <openmm/OpenMMException.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

namespace {
using Term = Modify::ReferenceModNonbondedKernel::Term;
using Modify::amber::Pair;
using Modify::amber::Setup;

// ---- 库仑 ----
auto CoulombPlain(double r2, double qq, const Setup & /*setup*/) -> Term {
    const double energy = qq / std::sqrt(r2);
    return {.energy = energy, .force_scale = energy / r2};
}

// E = qq (1/r + krf r^2 - crf)，截断外为零
auto CoulombReactionField(double r2, double qq, const Setup &setup) -> Term {
    if (r2 > setup.cutoff_sq) { return {}; }
    const double r_inv = 1.0 / std::sqrt(r2);
    return {.energy = qq * (r_inv + setup.krf * r2 - setup.crf),
            .force_scale = qq * (r_inv - 2.0 * setup.krf * r2) / r2};
}

// ---- LJ ----
auto VdwPlain(double r2, const Pair &pair, const Setup & /*setup*/) -> Term {
    const double r2_inv = 1.0 / r2;
    const double r6_inv = r2_inv * r2_inv * r2_inv;
    return {.energy = r6_inv * (pair.lj3 * r6_inv - pair.lj4),
            .force_scale = r6_inv * (pair.lj1 * r6_inv - pair.lj2) * r2_inv};
}

// 截断外为零；useSwitchingFunction 时在 [switch, cutoff] 乘以 OpenMM 的
// S(t) = 1 - 10 t^3 + 15 t^4 - 6 t^5
auto VdwCutoff(double r2, const Pair &pair, const Setup &setup) -> Term {
    if (r2 > setup.cutoff_sq) { return {}; }
    auto term = VdwPlain(r2, pair, setup);
    if (setup.use_switch) {
        const double r = std::sqrt(r2);
        if (r > setup.switch_distance) {
            const double width = setup.cutoff - setup.switch_distance;
            const double t = (r - setup.switch_distance) / width;
            const double s = 1.0 + t * t * t * (-10.0 + t * (15.0 - t * 6.0));
            const double ds = t * t * (-30.0 + t * (60.0 - t * 30.0)) / width;
            term.force_scale = s * term.force_scale - term.energy * ds / r;
            term.energy *= s;
        }
    }
    return term;
}

auto SelectCoulomb(Modify::amber::CoulombKind kind)
    -> Modify::ReferenceModNonbondedKernel::CoulombFunction {
    switch (kind) {
    case Modify::amber::CoulombKind::Plain:
        return CoulombPlain;
    case Modify::amber::CoulombKind::ReactionField:
        return CoulombReactionField;
    }
    throw OpenMM::OpenMMException("ModNonbonded: unknown Coulomb kind");
}

auto SelectVdw(Modify::amber::VdwKind kind)
    -> Modify::ReferenceModNonbondedKernel::VdwFunction {
    switch (kind) {
    case Modify::amber::VdwKind::Plain:
        return VdwPlain;
    case Modify::amber::VdwKind::Cutoff:
        return VdwCutoff;
    }
    throw OpenMM::OpenMMException("ModNonbonded: unknown vdW kind");
}
} // namespace

auto Modify::ReferenceModNonbondedKernel::initialize(
    const OpenMM::System &system, const ModNonbonded &force) -> void {
    setup = amber::LoadSetup(system, force);
    coulomb_function = SelectCoulomb(setup.coulomb);
    vdw_function = SelectVdw(setup.vdw);
    solute_positions.resize(setup.N);
    forces.resize(setup.N);
}

auto Modify::ReferenceModNonbondedKernel::execute(OpenMM::ContextImpl &context,
                                                  bool includeForces,
                                                  bool includeEnergy, int)
    -> double {
    const auto &data =
        *reinterpret_cast<OpenMM::ReferencePlatform::PlatformData *>(
            context.getPlatformData());
    const auto &full_positions = *data.positions;
    auto &full_forces = *data.forces;

    const int N = setup.N;
    for (int i = 0; i < N; ++i) {
        solute_positions[i] = full_positions[setup.solute_to_full[i]];
    }

    double energy = 0.0;
    std::ranges::fill(forces, OpenMM::Vec3());
    for (const auto &pair : setup.pairs) {
        const OpenMM::Vec3 r_ij =
            solute_positions[pair.i] - solute_positions[pair.j];
        const double r2 = r_ij.dot(r_ij);
        const auto coulomb = coulomb_function(r2, pair.qq, setup);
        const auto vdw = vdw_function(r2, pair, setup);
        energy += coulomb.energy + vdw.energy;
        const OpenMM::Vec3 force_i =
            r_ij * (coulomb.force_scale + vdw.force_scale);
        forces[pair.i] += force_i;
        forces[pair.j] -= force_i;
    }

    if (includeForces) {
#pragma omp parallel for
        for (int i = 0; i < N; ++i) {
            full_forces[setup.solute_to_full[i]] += forces[i];
        }
    }
    return includeEnergy ? energy : 0.0;
}
