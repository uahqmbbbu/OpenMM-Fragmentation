#include "CudaModMMKernel.h"

#include <openmm/State.h>

auto Modify::CudaModMMKernel::initialize(const OpenMM::System &system,
                                         const ModMM &force) -> void {
    (void)system;
    cu->setAsCurrent();
    atom_map.initialize(*cu, force.getSoluteToFull());
    solute_context = &force.getSoluteContext();

    N = solute_context->getSystem().getNumParticles();
    solute.initialize(*cu, N);
}

auto Modify::CudaModMMKernel::execute(OpenMM::ContextImpl &context,
                                      bool includeForces, bool includeEnergy,
                                      int) -> double {
    cu->setAsCurrent();
    solute.setPositions(context, atom_map, *solute_context);
    const OpenMM::State solute_state =
        solute_context->getState(OpenMM::State::Energy | OpenMM::State::Forces);
    const double energy = solute_state.getPotentialEnergy();

    if (includeForces) {
        solute.addForces(atom_map, solute_state.getForces(), -1.0);
    }
    cu->setAsCurrent();
    return includeEnergy ? -energy : 0.0;
}
