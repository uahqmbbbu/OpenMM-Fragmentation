#include "ReferenceModNonbondedKernel.h"

#include <cmath>
#include <iostream>

#include <openmm/OpenMMException.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

auto Modify::ReferenceModNonbondedKernel::initialize(
    const OpenMM::System &system, const ModNonbonded &force) -> void {
    (void)system;
    solute_to_full = force.getSoluteToFull();
    const auto &solute_system = force.getSoluteSystem();

    N = static_cast<int>(solute_system.getNumParticles());
    nb_i = force.getNonbondedI();
    nb_j = force.getNonbondedJ();
    solute_positions.resize(N);

    const double cutoff = force.getCutoff();
    if (cutoff <= 0.0) {
        throw OpenMM::OpenMMException("ModNonbonded: cutoff must be positive");
    }
    if (cutoff < 0.8) {
        std::cerr << "ModNonbonded: warning: cutoff below 0.8 nm may be too "
                     "small (Coulomb: "
                  << cutoff << " nm, vdW: " << cutoff << " nm)" << std::endl;
    }
    cutsq = cutoff * cutoff;

    extractNonbondedParameters(solute_system);
    buildAmberMatrix();
    pair_function = selectAmberPairFunction();
}

auto Modify::ReferenceModNonbondedKernel::execute(OpenMM::ContextImpl &context,
                                                  bool includeForces,
                                                  bool includeEnergy, int)
    -> double {
    const auto &data =
        *reinterpret_cast<OpenMM::ReferencePlatform::PlatformData *>(
            context.getPlatformData());
    auto *pos_ptr = data.positions->data();
    auto &forces = *data.forces;

    for (std::size_t i = 0; i < N; ++i) {
        solute_positions[i] = pos_ptr[solute_to_full[i]];
    }

    energy_nb = 0.0;
    forces_nb.assign(N, OpenMM::Vec3(0.0, 0.0, 0.0));
    for (std::size_t k = 0; k < nb_i.size(); ++k) {
        const int i = nb_i[k];
        const int j = nb_j[k];

        const nonbonded::Vec3 r_ij{
            solute_positions[i][0] - solute_positions[j][0],
            solute_positions[i][1] - solute_positions[j][1],
            solute_positions[i][2] - solute_positions[j][2]};
        auto result =
            pair_function(r_ij, qq[k], lj1[k], lj2[k], lj3[k], lj4[k], cutsq);

        energy_nb += result.energy;
        for (int axis = 0; axis < 3; ++axis) {
            forces_nb[i][axis] += result.force_i[axis];
            forces_nb[j][axis] += result.force_j[axis];
        }
    }

    if (includeForces) {
#pragma omp parallel for
        for (std::size_t i = 0; i < N; ++i) {
            for (int axis = 0; axis < 3; ++axis) {
                forces[solute_to_full[i]][axis] += forces_nb[i][axis];
            }
        }
    }
    return includeEnergy ? energy_nb : 0.0;
}

auto Modify::ReferenceModNonbondedKernel::ComputeCoulomb(
    const nonbonded::Vec3 &r_ij, double qq) -> nonbonded::PairResult {
    const double r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];

    nonbonded::PairResult result;
    result.energy = qq / std::sqrt(r2);
    const double force_scale = result.energy / r2;
    for (int k = 0; k < 3; ++k) {
        result.force_i[k] = force_scale * r_ij[k];
        result.force_j[k] = -force_scale * r_ij[k];
    }
    return result;
}

auto Modify::ReferenceModNonbondedKernel::ComputeCoulomb(
    const nonbonded::Vec3 &r_ij, double qq, double cutsq)
    -> nonbonded::PairResult {
    const double r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
    if (r2 > cutsq) { return {}; }
    return ComputeCoulomb(r_ij, qq);
}

auto Modify::ReferenceModNonbondedKernel::ComputeVdwl(
    const nonbonded::Vec3 &r_ij, double lj1, double lj2, double lj3, double lj4)
    -> nonbonded::PairResult {
    const double r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
    const double r2inv = 1.0 / r2;
    const double r6inv = r2inv * r2inv * r2inv;

    nonbonded::PairResult result;
    result.energy = r6inv * (lj3 * r6inv - lj4);
    const double force_scale = r6inv * (lj1 * r6inv - lj2);
    for (int k = 0; k < 3; ++k) {
        result.force_i[k] = force_scale * r_ij[k] / r2;
        result.force_j[k] = -force_scale * r_ij[k] / r2;
    }
    return result;
}

auto Modify::ReferenceModNonbondedKernel::ComputeVdwl(
    const nonbonded::Vec3 &r_ij, double lj1, double lj2, double lj3, double lj4,
    double cutsq) -> nonbonded::PairResult {
    const double r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
    if (r2 > cutsq) { return {}; }
    return ComputeVdwl(r_ij, lj1, lj2, lj3, lj4);
}

auto Modify::ReferenceModNonbondedKernel::ComputePairAll(
    const nonbonded::Vec3 &r_ij, double qq, double lj1, double lj2, double lj3,
    double lj4, double /*cutsq*/) -> nonbonded::PairResult {
    nonbonded::PairResult result;
    result += ComputeCoulomb(r_ij, qq);
    result += ComputeVdwl(r_ij, lj1, lj2, lj3, lj4);
    return result;
}

auto Modify::ReferenceModNonbondedKernel::ComputePairCutoff(
    const nonbonded::Vec3 &r_ij, double qq, double lj1, double lj2, double lj3,
    double lj4, double cutsq) -> nonbonded::PairResult {
    nonbonded::PairResult result;
    result += ComputeCoulomb(r_ij, qq, cutsq);
    result += ComputeVdwl(r_ij, lj1, lj2, lj3, lj4, cutsq);
    return result;
}

auto Modify::ReferenceModNonbondedKernel::ComputePairEwaldPme(
    const nonbonded::Vec3 &r_ij, double qq, double lj1, double lj2, double lj3,
    double lj4, double cutsq) -> nonbonded::PairResult {
    nonbonded::PairResult result;
    result += ComputeCoulomb(r_ij, qq);
    result += ComputeVdwl(r_ij, lj1, lj2, lj3, lj4, cutsq);
    return result;
}
