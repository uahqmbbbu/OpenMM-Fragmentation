#pragma once
#ifndef OPENMM_REFERENCE_MLPKERNEL_H_
#define OPENMM_REFERENCE_MLPKERNEL_H_

#include "MLPForce.h"
#include "MLPKernel.h"

#include <openmm/System.h>
#include <openmm/reference/ReferencePlatform.h>

namespace MLP {
// MLPForce 的 Reference 平台（CPU）实现。
class ReferenceMLPKernel : public MLPKernel {
  public:
    ReferenceMLPKernel(std::string name, const OpenMM::Platform &platform);
    ~ReferenceMLPKernel() override;
    auto initialize(const OpenMM::System &system, const MLPForce &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
};
} // namespace MLP

#endif // OPENMM_REFERENCE_MLPKERNEL_H_
