#pragma once
#ifndef OPENMM_REFERENCE_MLPKERNEL_H_
#define OPENMM_REFERENCE_MLPKERNEL_H_

#include "MLPForce.h"
#include "MLPKernel.h"

#include "ipc/shm_channel.h"

#include <openmm/System.h>
#include <openmm/reference/ReferencePlatform.h>

namespace MLP {
// MLPForce 的 Reference 平台（CPU）实现。
// 削薄后 kernel 只是共享内存通道: execute 把坐标/盒子写给 client,
// 等 client 写回能量和全体系力增量后累加进 OpenMM。
class ReferenceMLPKernel : public MLPKernel {
  public:
    ReferenceMLPKernel(std::string name, const OpenMM::Platform &platform);
    ~ReferenceMLPKernel() override;
    auto initialize(const OpenMM::System &system, const MLPForce &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    MLPipc::ServerChannel channel;
    long timeout_ms{300000};
    bool client_ready{false};
};
} // namespace MLP

#endif // OPENMM_REFERENCE_MLPKERNEL_H_
