#pragma once

#include <map>
#include <string>
#include <vector>

#include "ModMM.h"
#include "ModMMKernel.h"

#include <openmm/Kernel.h>
#include <openmm/internal/ForceImpl.h>

namespace Modify {
class ModMMImpl : public OpenMM::ForceImpl {
  public:
    explicit ModMMImpl(const ModMM &owner);

    auto initialize(OpenMM::ContextImpl &context) -> void override;
    [[nodiscard]] auto getOwner() const -> const ModMM & override {
        return owner;
    }
    auto calcForcesAndEnergy(OpenMM::ContextImpl &context, bool includeForces,
                             bool includeEnergy, int groups) -> double override;
    auto getDefaultParameters() -> std::map<std::string, double> override {
        return {};
    }
    auto getKernelNames() -> std::vector<std::string> override {
        return {ModMMKernel::Name()};
    }

  private:
    const ModMM &owner;
    OpenMM::Kernel kernel;
};
} // namespace Modify
