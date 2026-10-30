#include "ReferenceModAmoebaKernel.h"

#include <iostream>

#include <openmm/OpenMMException.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

auto Modify::ReferenceModAmoebaKernel::initialize(const OpenMM::System &system,
                                                  const ModAmoeba &force)
    -> void {
    (void)system;
    solute_to_full = force.getSoluteToFull();
    solute_system = &force.getSoluteSystem();

    N = static_cast<int>(solute_system->getNumParticles());
    nb_i = force.getNonbondedI();
    nb_j = force.getNonbondedJ();
    solute_positions.resize(N);

    cut_coul = force.getCutCoul();
    cut_vdwl = force.getCutVdwl();
    if (cut_coul <= 0.0 || cut_vdwl <= 0.0) {
        throw OpenMM::OpenMMException("ModAmoeba: cutoff must be positive");
    }
    if (cut_coul < 0.8 || cut_vdwl < 0.8) {
        std::cerr << "ModAmoeba: warning: cutoff below 0.8 nm may be too small "
                  << "(Coulomb: " << cut_coul << " nm, vdW: " << cut_vdwl
                  << " nm)" << std::endl;
    }
    cutsq_coul = cut_coul * cut_coul;
    cutsq_vdwl = cut_vdwl * cut_vdwl;

    extractNonbondedParameters(*solute_system);
}

auto Modify::ReferenceModAmoebaKernel::execute(OpenMM::ContextImpl &context,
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
    computeAmoebaNonbonded(solute_positions);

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

auto Modify::ReferenceModAmoebaKernel::computeAmoebaNonbonded(
    const std::vector<OpenMM::Vec3> &) -> void {
    throw OpenMM::OpenMMException(
        "ModAmoeba: AMOEBA nonbonded calculation is not implemented");
}
