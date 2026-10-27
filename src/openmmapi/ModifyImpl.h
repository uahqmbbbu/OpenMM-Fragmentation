#pragma once

#include "ModifyForce.h"
#include "ModifyKernel.h"

#include <openmm/Kernel.h>
#include <openmm/internal/ForceImpl.h>

#include <map>
#include <string>
#include <vector>

namespace Modify {
class ModifyImpl : public OpenMM::ForceImpl {
  public:
    explicit ModifyImpl(const ModifyForce &owner);

    auto initialize(OpenMM::ContextImpl &context) -> void override;
    [[nodiscard]] auto getOwner() const -> const ModifyForce & override {
        return owner;
    }
    auto calcForcesAndEnergy(OpenMM::ContextImpl &context, bool includeForces,
                             bool includeEnergy, int groups) -> double override;
    auto getDefaultParameters() -> std::map<std::string, double> override {
        return {};
    }
    auto getKernelNames() -> std::vector<std::string> override {
        return {ModifyKernel::Name()};
    }

  private:
    const ModifyForce &owner;
    OpenMM::Kernel kernel;
};
} // namespace Modify
