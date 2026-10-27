#pragma once

#include "ModifyKernel.h"

#include <utility>

namespace Modify {
class ReferenceModifyKernel : public ModifyKernel {
  public:
    ReferenceModifyKernel(std::string name,
                          const OpenMM::Platform &platform)
        : ModifyKernel(std::move(name), platform) {}

    auto initialize(const OpenMM::System &system,
                    const ModifyForce &force) -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;
};
} // namespace Modify
