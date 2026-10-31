#include <cstdlib>
#include <iostream>

#include "CudaModMLPKernel.h"

#include <openmm/OpenMMException.h>

auto Modify::CudaModMLPKernel::initialize(const OpenMM::System &system,
                                          const ModMLP &force) -> void {
    (void)system;
    channel = &force.getChannel();
    N = static_cast<int>(force.getSoluteToFull().size());
    atom_map.initialize(*cu, force.getSoluteToFull());
    transfer.initialize(*cu);
    device_positions.initialize<double>(*cu, 4 * N, "modMLPPositions");
    device_forces.initialize<double>(*cu, 4 * N, "modMLPForces");
    packed_positions.resize(4 * N);
    packed_forces.resize(4 * N);
    solute_positions.resize(N);

    if (const char *env = std::getenv("MLP_SHM_TIMEOUT_MS")) {
        timeout_ms = std::atol(env);
    }
    if (static_cast<MLPipc::u32>(N) != channel->header->num_atoms) {
        throw OpenMM::OpenMMException(
            "ModMLP: solute atom count does not match shm channel");
    }

    std::cout << "MLP shm channel ready: /dev/shm" << channel->name << " ("
              << channel->header->num_atoms
              << " atoms). Waiting for client attach..." << std::endl;
    if (!MLPipc::server::WaitClientReady(*channel, timeout_ms)) {
        throw OpenMM::OpenMMException("ModMLP: no client attached to /dev/shm" +
                                      channel->name + " within timeout");
    }
    std::cout << "MLP shm client attached." << std::endl;
}

auto Modify::CudaModMLPKernel::execute(OpenMM::ContextImpl &context,
                                       bool includeForces, bool includeEnergy,
                                       int) -> double {
    (void)context;
    transfer.gather(*cu, atom_map.getDeviceArray(), device_positions, N);
    device_positions.download(packed_positions);
    for (int i = 0; i < N; ++i) {
        solute_positions[i] =
            OpenMM::Vec3(packed_positions[4 * i], packed_positions[4 * i + 1],
                         packed_positions[4 * i + 2]);
    }

    MLPipc::server::Request(*channel,
                            reinterpret_cast<double *>(solute_positions.data()),
                            includeEnergy, includeForces);
    if (!MLPipc::server::WaitResponse(*channel, timeout_ms)) {
        throw OpenMM::OpenMMException(
            "ModMLP: client response timeout on /dev/shm" + channel->name +
            " (request #" +
            std::to_string(channel->header->request_seq.load()) + ")");
    }

    const double energy = channel->header->energy;
    if (includeForces) {
        const auto *forces = reinterpret_cast<const double *>(channel->data);
        for (int i = 0; i < N; ++i) {
            for (int axis = 0; axis < 3; ++axis) {
                packed_forces[4 * i + axis] = forces[3 * i + axis];
            }
            packed_forces[4 * i + 3] = 0.0;
        }
        device_forces.upload(packed_forces);
        transfer.scatter(*cu, atom_map.getDeviceArray(), device_forces, N, 1.0);
    }
    return includeEnergy ? energy : 0.0;
}
