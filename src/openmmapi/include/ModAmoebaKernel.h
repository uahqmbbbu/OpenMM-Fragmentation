#pragma once

#include <string>

#include "ModAmoeba.h"

#include <openmm/KernelImpl.h>
#include <openmm/Platform.h>
#include <openmm/System.h>

namespace OpenMM {
class ContextImpl;
}

namespace Modify {
class ModAmoebaKernel : public OpenMM::KernelImpl {
  public:
    static auto Name() -> std::string { return "ModAmoeba"; }

    ModAmoebaKernel(std::string name, const OpenMM::Platform &platform)
        : KernelImpl(name, platform) {}
    ~ModAmoebaKernel() override = default;

    virtual auto initialize(const OpenMM::System &system,
                            const ModAmoeba &force) -> void = 0;
    virtual auto execute(OpenMM::ContextImpl &context, bool includeForces,
                         bool includeEnergy, int groups) -> double = 0;
};
} // namespace Modify
