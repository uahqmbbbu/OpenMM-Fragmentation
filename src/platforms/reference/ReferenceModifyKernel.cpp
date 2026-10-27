#include "ReferenceModifyKernel.h"

auto Modify::ReferenceModifyKernel::initialize(const OpenMM::System &system,
                                               const ModifyForce &force)
    -> void {
    solute_context = &force.getSoluteContext();
}

auto Modify::ReferenceModifyKernel::execute(OpenMM::ContextImpl &context,
                                            bool includeForces,
                                            bool includeEnergy, int groups)
    -> double {
    const OpenMM::State solute_state = solute_context->getState(
        OpenMM::State::Energy | OpenMM::State::Positions |
        OpenMM::State::Forces);

    energy_amoeba = solute_state.getPotentialEnergy();
    forces_amoeba = solute_state.getForces();

    return energy_amoeba;
}
