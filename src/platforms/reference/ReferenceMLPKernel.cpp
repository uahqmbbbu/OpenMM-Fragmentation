#include <cstdlib>
#include <iostream>

#include "MLPForce.h"
#include "ReferenceMLPKernel.h"

#include <openmm/OpenMMException.h>
#include <openmm/System.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

using namespace MLP;

using OpenMM::ContextImpl;
using OpenMM::OpenMMException;
using OpenMM::Platform;
using OpenMM::ReferencePlatform;
using OpenMM::System;
using OpenMM::Vec3;

ReferenceMLPKernel::ReferenceMLPKernel(std::string name,
                                       const Platform &platform)
    : MLPKernel(name, platform) {}

ReferenceMLPKernel::~ReferenceMLPKernel() {
    if (channel.header != nullptr) {
        std::cout << "MLP shm channel shutdown: /dev/shm" << channel.name
                  << std::endl;
        MLPipc::ServerDestroy(channel);
    }
}

auto ReferenceMLPKernel::initialize(const System &system, const MLPForce &force)
    -> void {
    if (channel.header != nullptr) { MLPipc::ServerDestroy(channel); }
    channel = MLPipc::ServerCreate(force.getShmName(), system.getNumParticles(),
                                   force.getTopoBlob());

    if (const char *env = std::getenv("MLP_SHM_TIMEOUT_MS")) {
        timeout_ms = std::atol(env);
    }

    std::cout << "MLP shm channel ready: /dev/shm" << channel.name << " ("
              << system.getNumParticles()
              << " atoms). Waiting for client attach..." << std::endl;
}

auto ReferenceMLPKernel::execute(ContextImpl &context, bool includeForces,
                                 bool includeEnergy, int /*groups*/) -> double {
    if (!client_ready) {
        if (!MLPipc::ServerWaitClientReady(channel, timeout_ms)) {
            throw OpenMMException("MLPForce: no client attached to /dev/shm" +
                                  channel.name + " within timeout");
        }
        client_ready = true;
        std::cout << "MLP shm client attached." << std::endl;
    }

    const auto &sys = context.getSystem();
    const auto &data = *reinterpret_cast<ReferencePlatform::PlatformData *>(
        context.getPlatformData());

    // 盒子: 非周期体系全 0, 由 client 自行决定如何用
    double box9[9] = {0.0};
    if (sys.usesPeriodicBoundaryConditions()) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                box9[3 * i + j] = data.periodicBoxVectors[i][j];
            }
        }
    }

    const auto *pos_ptr =
        reinterpret_cast<const double *>(data.positions->data());
    const MLPipc::u32 seq = MLPipc::ServerRequest(channel, pos_ptr, box9,
                                                  includeEnergy, includeForces);

    if (!MLPipc::ServerWaitResponse(channel, seq, timeout_ms)) {
        throw OpenMMException("MLPForce: client response timeout on /dev/shm" +
                              channel.name + " (request #" +
                              std::to_string(seq) + ")");
    }

    if (includeForces) {
        // client 写回的是全体系力增量, 累加进 OpenMM
        const double *f = MLPipc::Forces(channel);
        std::vector<Vec3> &forces = *data.forces;
        const std::size_t n = channel.NumAtoms();
#pragma omp parallel for
        for (std::size_t i = 0; i < n; ++i) {
            forces[i][0] += f[3 * i + 0];
            forces[i][1] += f[3 * i + 1];
            forces[i][2] += f[3 * i + 2];
        }
    }

    return includeEnergy ? channel.header->energy : 0.0;
}
