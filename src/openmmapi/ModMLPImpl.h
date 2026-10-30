#pragma once

#include <map>
#include <string>
#include <vector>

#include "ModMLP.h"
#include "ModMLPKernel.h"

#include <openmm/Kernel.h>
#include <openmm/internal/ForceImpl.h>

namespace Modify {
class ModMLPImpl : public OpenMM::ForceImpl {
  public:
    explicit ModMLPImpl(const ModMLP &owner);

    auto initialize(OpenMM::ContextImpl &context) -> void override;
    [[nodiscard]] auto getOwner() const -> const ModMLP & override {
        return owner;
    }
    auto calcForcesAndEnergy(OpenMM::ContextImpl &context, bool includeForces,
                             bool includeEnergy, int groups) -> double override;
    auto getDefaultParameters() -> std::map<std::string, double> override {
        return {};
    }
    auto getKernelNames() -> std::vector<std::string> override {
        return {ModMLPKernel::Name()};
    }

  private:
    const ModMLP &owner;
    OpenMM::Kernel kernel;
};
} // namespace Modify
