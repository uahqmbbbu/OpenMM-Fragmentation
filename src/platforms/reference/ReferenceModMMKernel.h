#pragma once

#include <string>
#include <utility>
#include <vector>

#include "ModMMKernel.h"

namespace Modify {
class ReferenceModMMKernel : public ModMMKernel {
  public:
    ReferenceModMMKernel(std::string name, const OpenMM::Platform &platform)
        : ModMMKernel(std::move(name), platform) {}

    auto initialize(const OpenMM::System &system, const ModMM &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    std::vector<int> solute_to_full;
    OpenMM::Context *solute_context{nullptr};

    int N{0};
    std::vector<OpenMM::Vec3> solute_positions;
};
} // namespace Modify
