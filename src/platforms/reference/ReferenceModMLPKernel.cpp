#include "ReferenceModMLPKernel.h"

#include <cstdlib>
#include <iostream>

#include <openmm/OpenMMException.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

auto Modify::ReferenceModMLPKernel::initialize(const OpenMM::System &system,
                                               const ModMLP &force) -> void {
    (void)system;
    solute_to_full = force.getSoluteToFull();
    channel = &force.getChannel();

    N = static_cast<int>(solute_to_full.size());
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
        const auto reason = MLPipc::server::FailureReason(*channel);
        throw OpenMM::OpenMMException(
            "ModMLP: no client attached to /dev/shm" + channel->name +
            (reason.empty() ? " within timeout" : " (" + reason + ")"));
    }
    std::cout << "MLP shm client attached." << std::endl;
}

auto Modify::ReferenceModMLPKernel::execute(OpenMM::ContextImpl &context,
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

    MLPipc::server::Request(*channel,
                            reinterpret_cast<double *>(solute_positions.data()),
                            includeEnergy, includeForces);
    if (!MLPipc::server::WaitResponse(*channel, timeout_ms)) {
        const auto reason = MLPipc::server::FailureReason(*channel);
        throw OpenMM::OpenMMException(
            "ModMLP: " + (reason.empty() ? "client response timeout" : reason) +
            " on /dev/shm" + channel->name + " (request #" +
            std::to_string(channel->header->request_seq.load()) + ")");
    }

    const double energy = channel->header->energy;
    if (includeForces) {
        auto forces = reinterpret_cast<OpenMM::Vec3 *>(channel->data);
#pragma omp parallel for
        for (std::size_t i = 0; i < N; ++i) {
            force_ptr[solute_to_full[i]] += forces[i];
        }
    }
    return includeEnergy ? energy : 0.0;
}
