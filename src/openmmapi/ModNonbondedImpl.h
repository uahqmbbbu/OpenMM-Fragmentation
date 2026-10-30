#pragma once

#include <map>
#include <string>
#include <vector>

#include "ModNonbonded.h"
#include "ModNonbondedKernel.h"

#include <openmm/Kernel.h>
#include <openmm/internal/ForceImpl.h>

namespace Modify {
class ModNonbondedImpl : public OpenMM::ForceImpl {
  public:
    explicit ModNonbondedImpl(const ModNonbonded &owner);

    auto initialize(OpenMM::ContextImpl &context) -> void override;
    [[nodiscard]] auto getOwner() const -> const ModNonbonded & override {
        return owner;
    }
    auto calcForcesAndEnergy(OpenMM::ContextImpl &context, bool includeForces,
                             bool includeEnergy, int groups) -> double override;
    auto getDefaultParameters() -> std::map<std::string, double> override {
        return {};
    }
    auto getKernelNames() -> std::vector<std::string> override {
        return {ModNonbondedKernel::Name()};
    }

  private:
    const ModNonbonded &owner;
    OpenMM::Kernel kernel;
};
} // namespace Modify
