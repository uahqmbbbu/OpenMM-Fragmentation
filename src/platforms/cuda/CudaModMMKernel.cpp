#include "CudaModMMKernel.h"

#include <openmm/State.h>

auto Modify::CudaModMMKernel::initialize(const OpenMM::System &system,
                                         const ModMM &force) -> void {
    (void)system;
    transfer.initialize(*cu);
    atom_map.initialize(*cu, force.getSoluteToFull());
    solute_context = &force.getSoluteContext();

    N = solute_context->getSystem().getNumParticles();
    solute_positions.resize(N);
    packed_positions.resize(4 * static_cast<size_t>(N));
    packed_forces.resize(4 * static_cast<size_t>(N));
    device_positions.initialize<double>(*cu, 4 * static_cast<size_t>(N),
                                        "modMMPositions");
    device_forces.initialize<double>(*cu, 4 * static_cast<size_t>(N),
                                     "modMMForces");
}

auto Modify::CudaModMMKernel::execute(OpenMM::ContextImpl &context,
                                      bool includeForces, bool includeEnergy,
                                      int) -> double {

    transfer.gather(*cu, atom_map.getDeviceArray(), device_positions, N);
    device_positions.download(packed_positions);
    for (std::size_t i = 0; i < N; ++i) {
        solute_positions[i] =
            OpenMM::Vec3(packed_positions[4 * i], packed_positions[4 * i + 1],
                         packed_positions[4 * i + 2]);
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

    if (includeForces) {
        const auto &forces = solute_state.getForces();
        for (int i = 0; i < N; ++i) {
            packed_forces[4 * i + 0] = forces[i][0];
            packed_forces[4 * i + 1] = forces[i][1];
            packed_forces[4 * i + 2] = forces[i][2];
            packed_forces[4 * i + 3] = 0.0;
        }
        cu->setAsCurrent();
        device_forces.upload(packed_forces);
        transfer.scatter(*cu, atom_map.getDeviceArray(), device_forces, N,
                         -1.0);
    }
    return includeEnergy ? -energy : 0.0;
}
