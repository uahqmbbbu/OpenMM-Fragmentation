#include "ModMLPImpl.h"

#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/internal/ContextImpl.h>

Modify::ModMLPImpl::ModMLPImpl(const ModMLP &owner) : owner(owner) {}

auto Modify::ModMLPImpl::initialize(OpenMM::ContextImpl &context) -> void {
    const OpenMM::Platform &platform = context.getPlatform();
    try {
        kernel = platform.createKernel(ModMLPKernel::Name(), context);
        kernel.getAs<ModMLPKernel>().initialize(context.getSystem(), owner);
    } catch (const OpenMM::OpenMMException &ex) {
        throw OpenMM::OpenMMException("ModMLP could not create kernel: " +
                                      std::string(ex.what()));
    }
}

auto Modify::ModMLPImpl::calcForcesAndEnergy(OpenMM::ContextImpl &context,
                                             bool includeForces,
                                             bool includeEnergy, int groups)
    -> double {
    if ((groups & (1 << owner.getForceGroup())) != 0) {
        return kernel.getAs<ModMLPKernel>().execute(context, includeForces,
                                                    includeEnergy, groups);
    }
    return 0.0;
}
