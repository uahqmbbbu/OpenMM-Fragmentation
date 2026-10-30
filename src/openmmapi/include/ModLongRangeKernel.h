#pragma once

#include <string>

#include "ModLongRange.h"

#include <openmm/KernelImpl.h>
#include <openmm/Platform.h>
#include <openmm/System.h>

namespace OpenMM {
class ContextImpl;
}

namespace Modify {
class ModLongRangeKernel : public OpenMM::KernelImpl {
  public:
    static auto Name() -> std::string { return "ModLongRange"; }

    ModLongRangeKernel(std::string name, const OpenMM::Platform &platform)
        : KernelImpl(name, platform) {}
    ~ModLongRangeKernel() override = default;

    virtual auto initialize(const OpenMM::System &system,
                            const ModLongRange &force) -> void = 0;
    virtual auto execute(OpenMM::ContextImpl &context, bool includeForces,
                         bool includeEnergy, int groups) -> double = 0;
};
} // namespace Modify
