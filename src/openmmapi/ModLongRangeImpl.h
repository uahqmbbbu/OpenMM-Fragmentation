#pragma once

#include <map>
#include <string>
#include <vector>

#include "ModLongRange.h"
#include "ModLongRangeKernel.h"

#include <openmm/Kernel.h>
#include <openmm/internal/ForceImpl.h>

namespace Modify {
class ModLongRangeImpl : public OpenMM::ForceImpl {
  public:
    explicit ModLongRangeImpl(const ModLongRange &owner);

    auto initialize(OpenMM::ContextImpl &context) -> void override;
    [[nodiscard]] auto getOwner() const -> const ModLongRange & override {
        return owner;
    }
    auto calcForcesAndEnergy(OpenMM::ContextImpl &context, bool includeForces,
                             bool includeEnergy, int groups) -> double override;
    auto getDefaultParameters() -> std::map<std::string, double> override {
        return {};
    }
    auto getKernelNames() -> std::vector<std::string> override {
        return {ModLongRangeKernel::Name()};
    }

  private:
    const ModLongRange &owner;
    OpenMM::Kernel kernel;
};
} // namespace Modify
