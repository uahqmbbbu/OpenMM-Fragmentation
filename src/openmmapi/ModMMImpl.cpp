#include "ModMMImpl.h"

#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/internal/ContextImpl.h>

Modify::ModMMImpl::ModMMImpl(const ModMM &owner) : owner(owner) {}

auto Modify::ModMMImpl::initialize(OpenMM::ContextImpl &context) -> void {
    const OpenMM::Platform &platform = context.getPlatform();
    try {
        kernel = platform.createKernel(ModMMKernel::Name(), context);
        kernel.getAs<ModMMKernel>().initialize(context.getSystem(), owner);
    } catch (const OpenMM::OpenMMException &ex) {
        throw OpenMM::OpenMMException("ModMM could not create kernel: " +
                                      std::string(ex.what()));
    }
}

auto Modify::ModMMImpl::calcForcesAndEnergy(OpenMM::ContextImpl &context,
                                            bool includeForces,
                                            bool includeEnergy, int groups)
    -> double {
    if ((groups & (1 << owner.getForceGroup())) != 0) {
        return kernel.getAs<ModMMKernel>().execute(context, includeForces,
                                                   includeEnergy, groups);
    }
    return 0.0;
}
