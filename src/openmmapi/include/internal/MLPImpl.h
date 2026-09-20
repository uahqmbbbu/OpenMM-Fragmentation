#pragma once
#ifndef OPENMM_MLPIMPL_H_
#define OPENMM_MLPIMPL_H_

#include "MLPForce.h"
#include "MLPKernel.h"
#include "windowsExportMLP.h"

#include <openmm/Kernel.h>
#include <openmm/internal/ForceImpl.h>

namespace MLP {
class OPENMM_EXPORT_MLP MLPImpl : public OpenMM::ForceImpl {
  public:
    explicit MLPImpl(const MLPForce &owner);
    ~MLPImpl() override = default;

    auto initialize(OpenMM::ContextImpl &context) -> void override;
    auto getOwner() const -> const MLPForce & override { return owner; }

    auto updateContextState(OpenMM::ContextImpl &context, bool &forcesInvalid)
        -> void override {}

    auto calcForcesAndEnergy(OpenMM::ContextImpl &context, bool includeForces,
                             bool includeEnergy, int groups) -> double override;

    auto getDefaultParameters() -> std::map<std::string, double> override {
        return std::map<std::string, double>();
    }
    auto getKernelNames() -> std::vector<std::string> override {
        return {MLPKernel::Name()};
    }

  private:
    const MLPForce &owner; // 引用原 Force
    OpenMM::Kernel kernel;     // 由 Platform 创建的 Kernel 实例
};
} // namespace MLP

#endif // OPENMM_MLPIMPL_H_
