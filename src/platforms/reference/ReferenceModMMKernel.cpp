#include "ReferenceModMMKernel.h"

#include <openmm/State.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

auto Modify::ReferenceModMMKernel::initialize(const OpenMM::System &system,
                                              const ModMM &force) -> void {
    (void)system;
    solute_to_full = force.getSoluteToFull();
    solute_context = &force.getSoluteContext();

    N = static_cast<int>(solute_context->getSystem().getNumParticles());
    solute_positions.resize(N);
}

auto Modify::ReferenceModMMKernel::execute(OpenMM::ContextImpl &context,
                                           bool includeForces,
                                           bool includeEnergy, int) -> double {
    const auto &data =
        *reinterpret_cast<OpenMM::ReferencePlatform::PlatformData *>(
            context.getPlatformData());
    auto pos_ptr = data.positions->data();
    auto force_ptr = data.forces->data();

#pragma omp parallel for
    for (std::size_t i = 0; i < N; ++i) {
        solute_positions[i] = pos_ptr[solute_to_full[i]];
    }

    if (solute_context->getSystem().usesPeriodicBoundaryConditions()) {
        OpenMM::Vec3 a, b, c;
        context.getPeriodicBoxVectors(a, b, c);
        solute_context->setPeriodicBoxVectors(a, b, c);
    }

    solute_context->setPositions(solute_positions);
    const OpenMM::State solute_state =
        solute_context->getState(OpenMM::State::Energy | OpenMM::State::Forces);
    const double energy = solute_state.getPotentialEnergy();
    auto forces = solute_state.getForces().data();

    if (includeForces) {
#pragma omp parallel for
        for (std::size_t i = 0; i < N; ++i) {
            force_ptr[solute_to_full[i]] -= forces[i];
        }
    }
    return includeEnergy ? -energy : 0.0;
}
