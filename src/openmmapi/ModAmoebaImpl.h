#pragma once

#include <map>
#include <string>
#include <vector>

#include "ModAmoeba.h"
#include "ModAmoebaKernel.h"

#include <openmm/Kernel.h>
#include <openmm/internal/ForceImpl.h>

namespace Modify {
class ModAmoebaImpl : public OpenMM::ForceImpl {
  public:
    explicit ModAmoebaImpl(const ModAmoeba &owner);

    auto initialize(OpenMM::ContextImpl &context) -> void override;
    [[nodiscard]] auto getOwner() const -> const ModAmoeba & override {
        return owner;
    }
    auto calcForcesAndEnergy(OpenMM::ContextImpl &context, bool includeForces,
                             bool includeEnergy, int groups) -> double override;
    auto getDefaultParameters() -> std::map<std::string, double> override {
        return {};
    }
    auto getKernelNames() -> std::vector<std::string> override {
        return {ModAmoebaKernel::Name()};
    }

  private:
    const ModAmoeba &owner;
    OpenMM::Kernel kernel;
};
} // namespace Modify
