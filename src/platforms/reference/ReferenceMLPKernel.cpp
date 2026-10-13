#include <cstdlib>
#include <exception>
#include <iostream>

#include "topology/topo_serialize.h"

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
    } // ServerChannel 析构自动广播关闭/解映射/unlink
}

auto ReferenceMLPKernel::initialize(const System &system, const MLPForce &force)
    -> void {
    periodic_ = system.usesPeriodicBoundaryConditions();

    channel.Destroy(); // 同名重建: 先销毁旧通道再申请, 否则析构会摘错名字

    const auto &blob = force.getTopoBlob();
    topo_ser::TopoCounts counts;
    try {
        counts = TopoSerializedCounts(blob.data(), blob.size());
    } catch (const std::exception &err) {
        throw OpenMMException(std::string("MLPForce: ") + err.what());
    }
    if (counts.n != system.getNumParticles()) {
        throw OpenMMException(
            "MLPForce: topology atom count does not match system");
    }

    // 通道原子数 = necessary_n, 不是 topo.n; 坐标/力都只传这一段
    channel = MLPipc::ServerCreate(
        force.getShmName(), static_cast<MLPipc::u32>(counts.necessary_n), blob);

    if (const char *env = std::getenv("MLP_SHM_TIMEOUT_MS")) {
        timeout_ms = std::atol(env);
    }

    std::cout << "MLP shm channel ready: /dev/shm" << channel.name << " ("
              << counts.necessary_n << "/" << counts.n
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

    const auto &data = *reinterpret_cast<ReferencePlatform::PlatformData *>(
        context.getPlatformData());

    // 盒子: 非周期体系全 0, 由 client 自行决定如何用。是否周期在 initialize
    // 已确定; 盒子向量本身每步可能变, 所以拷贝留在这里。
    double box9[9] = {0.0};
    if (periodic_) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                box9[3 * i + j] = data.periodicBoxVectors[i][j];
            }
        }
    }

    const auto *pos_ptr =
        reinterpret_cast<const double *>(data.positions->data());
    const std::size_t n = channel.header->num_atoms;
    if (!MLPipc::ServerStep(channel, pos_ptr, box9, includeEnergy,
                            includeForces, timeout_ms)) {
        throw OpenMMException(
            "MLPForce: client response timeout on /dev/shm" + channel.name +
            " (request #" + std::to_string(channel.header->request_seq) + ")");
    }

    if (includeForces) {
        // client 写回的是前缀力增量 (与坐标共用同一块缓冲区), 只累加这一段
        const double *f = channel.data;
        std::vector<Vec3> &forces = *data.forces;
#pragma omp parallel for
        for (std::size_t i = 0; i < n; ++i) {
            forces[i][0] += f[3 * i + 0];
            forces[i][1] += f[3 * i + 1];
            forces[i][2] += f[3 * i + 2];
        }
    }

    return includeEnergy ? *channel.energy : 0.0;
}
