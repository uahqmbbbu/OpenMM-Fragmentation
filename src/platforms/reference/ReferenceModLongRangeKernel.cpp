#include "ReferenceModLongRangeKernel.h"

#include <iostream>

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/OpenMMException.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

auto Modify::ReferenceModLongRangeKernel::initialize(
    const OpenMM::System &system, const ModLongRange &force) -> void {
    (void)system;
    solute_context = &force.getSoluteContext();
    auto &solute_system = solute_context->getSystem();

    N = static_cast<int>(solute_system.getNumParticles());
    solute_to_full = force.getSoluteToFull();
    nb_i = force.getNonbondedI();
    nb_j = force.getNonbondedJ();
    solute_positions.resize(N);

    cut_coul = force.getCutCoul();
    cut_vdwl = force.getCutVdwl();
    if (cut_coul <= 0.0 || cut_vdwl <= 0.0) {
        throw OpenMM::OpenMMException("ModLongRange: cutoff must be positive");
    }
    if (cut_coul < 0.8 || cut_vdwl < 0.8) {
        std::cerr << "ModLongRange: warning: cutoff below 0.8 nm may be too "
                     "small (Coulomb: "
                  << cut_coul << " nm, vdW: " << cut_vdwl << " nm)" << std::endl;
    }
    cutsq_coul = cut_coul * cut_coul;
    cutsq_vdwl = cut_vdwl * cut_vdwl;

    extractNonbondedParameters(solute_system);
    if (!use_amoeba) {
        buildAmberMatrix();
        amber_pair_function = selectAmberPairFunction();
        nonbonded_function =
            &ReferenceModLongRangeKernel::computeAmberNonbonded;
    } else {
        nonbonded_function =
            &ReferenceModLongRangeKernel::computeAmoebaNonbonded;
    }
}

auto Modify::ReferenceModLongRangeKernel::execute(
    OpenMM::ContextImpl &context, bool includeForces, bool includeEnergy, int)
    -> double {
    const auto &data =
        *reinterpret_cast<OpenMM::ReferencePlatform::PlatformData *>(
            context.getPlatformData());
    auto *pos_ptr = data.positions->data();
    auto &forces = *data.forces;

    for (std::size_t i = 0; i < N; ++i) {
        solute_positions[i] = pos_ptr[solute_to_full[i]];
    }

    ind_dipoles.clear();
    if (use_amoeba) {
        solute_context->setPositions(solute_positions);
        const_cast<OpenMM::AmoebaMultipoleForce *>(amoeba_multipole)
            ->getInducedDipoles(*solute_context, ind_dipoles);
    }
    energy_nb = 0.0;
    forces_nb.assign(N, OpenMM::Vec3(0.0, 0.0, 0.0));
    (this->*nonbonded_function)(solute_positions);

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
