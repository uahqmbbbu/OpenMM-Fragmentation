#include "ReferenceModMMKernel.h"
#include "ReferenceSoluteContext.h"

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
    UpdateSoluteContext(context, solute_to_full, solute_positions,
                        *solute_context);
    const OpenMM::State solute_state =
        solute_context->getState(OpenMM::State::Energy | OpenMM::State::Forces);
    const double energy = solute_state.getPotentialEnergy();
    const auto &forces = solute_state.getForces();

    if (includeForces) {
        const auto &data =
            *reinterpret_cast<OpenMM::ReferencePlatform::PlatformData *>(
                context.getPlatformData());
        auto &full_forces = *data.forces;
#pragma omp parallel for
        for (int i = 0; i < N; ++i) {
            full_forces[solute_to_full[i]] -= forces[i];
        }
    }
    return includeEnergy ? -energy : 0.0;
}
