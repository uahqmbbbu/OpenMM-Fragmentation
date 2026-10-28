#include "ReferenceModifyKernel.h"

#include <cstdlib>
#include <iostream>

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/OpenMMException.h>

auto Modify::ReferenceModifyKernel::initialize(const OpenMM::System &system,
                                               const ModifyForce &force)
    -> void {
    (void)system;
    solute_context = &force.getSoluteContext();
    channel = &force.getChannel();

    const auto &solute_system = solute_context->getSystem();
    if (static_cast<MLPipc::u32>(solute_system.getNumParticles()) !=
        channel->header->num_atoms) {
        throw OpenMM::OpenMMException(
            "ModifyForce: solute atom count does not match shm channel");
    }
    extractNonbondedParameters(solute_system);

    if (const char *env = std::getenv("MLP_SHM_TIMEOUT_MS")) {
        timeout_ms = std::atol(env);
    }

    std::cout << "MLP shm channel ready: /dev/shm" << channel->name << " ("
              << channel->header->num_atoms
              << " atoms). Waiting for client attach..." << std::endl;
    if (!MLPipc::server::WaitClientReady(*channel, timeout_ms)) {
        throw OpenMM::OpenMMException(
            "ModifyForce: no client attached to /dev/shm" + channel->name +
            " within timeout");
    }
    std::cout << "MLP shm client attached." << std::endl;
}

auto Modify::ReferenceModifyKernel::execute(OpenMM::ContextImpl &,
                                            bool includeForces,
                                            bool includeEnergy, int) -> double {
    const OpenMM::State solute_state = solute_context->getState(
        OpenMM::State::Energy | OpenMM::State::Positions |
        OpenMM::State::Forces);

    energy_mm = solute_state.getPotentialEnergy();
    forces_mm = solute_state.getForces();

    ind_dipoles.clear();
    if (use_amoeba) {
        amoeba_multipole->getInducedDipoles(*solute_context, ind_dipoles);
    }

    const auto &positions = solute_state.getPositions();
    current_pos.resize(positions.size() * 3);
    for (std::size_t i = 0; i < positions.size(); ++i) {
        current_pos[3 * i] = positions[i][0];
        current_pos[3 * i + 1] = positions[i][1];
        current_pos[3 * i + 2] = positions[i][2];
    }

    MLPipc::server::Request(*channel, current_pos.data(), includeEnergy,
                            includeForces);
    if (!MLPipc::server::WaitResponse(*channel, timeout_ms)) {
        throw OpenMM::OpenMMException(
            "ModifyForce: client response timeout on /dev/shm" + channel->name +
            " (request #" +
            std::to_string(channel->header->request_seq.load()) + ")");
    }

    return energy_mm;
}
