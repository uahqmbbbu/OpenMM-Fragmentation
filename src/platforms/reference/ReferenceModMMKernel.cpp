#include "ReferenceModMMKernel.h"

#include <openmm/State.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

auto Modify::ReferenceModMMKernel::initialize(const OpenMM::System &system,
                                              const ModMM &force) -> void {
    (void)system;
    solute_context = &force.getSoluteContext();
    N = static_cast<int>(solute_context->getSystem().getNumParticles());
    solute_to_full = force.getSoluteToFull();
    solute_positions.resize(N);
}

auto Modify::ReferenceModMMKernel::execute(OpenMM::ContextImpl &context,
                                           bool includeForces,
                                           bool includeEnergy, int) -> double {
    const auto &data =
        *reinterpret_cast<OpenMM::ReferencePlatform::PlatformData *>(
            context.getPlatformData());
    auto *pos_ptr = data.positions->data();
    auto &forces = *data.forces;

    for (std::size_t i = 0; i < N; ++i) {
        solute_positions[i] = pos_ptr[solute_to_full[i]];
    }

    solute_context->setPositions(solute_positions);
    const OpenMM::State solute_state =
        solute_context->getState(OpenMM::State::Energy | OpenMM::State::Forces);
    const auto &forces_mm = solute_state.getForces();

    if (includeForces) {
#pragma omp parallel for
        for (std::size_t i = 0; i < N; ++i) {
            for (int axis = 0; axis < 3; ++axis) {
                forces[solute_to_full[i]][axis] -= forces_mm[i][axis];
            }
        }
    }
    return includeEnergy ? -solute_state.getPotentialEnergy() : 0.0;
}
