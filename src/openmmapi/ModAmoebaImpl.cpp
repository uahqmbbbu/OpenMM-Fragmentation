#include "ModAmoebaImpl.h"

#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/internal/ContextImpl.h>

Modify::ModAmoebaImpl::ModAmoebaImpl(const ModAmoeba &owner) : owner(owner) {}

auto Modify::ModAmoebaImpl::initialize(OpenMM::ContextImpl &context) -> void {
    const OpenMM::Platform &platform = context.getPlatform();
    try {
        kernel = platform.createKernel(ModAmoebaKernel::Name(), context);
        kernel.getAs<ModAmoebaKernel>().initialize(context.getSystem(), owner);
    } catch (const OpenMM::OpenMMException &ex) {
        throw OpenMM::OpenMMException("ModAmoeba could not create kernel: " +
                                      std::string(ex.what()));
    }
}

auto Modify::ModAmoebaImpl::calcForcesAndEnergy(OpenMM::ContextImpl &context,
                                                bool includeForces,
                                                bool includeEnergy, int groups)
    -> double {
    if ((groups & (1 << owner.getForceGroup())) != 0) {
        return kernel.getAs<ModAmoebaKernel>().execute(context, includeForces,
                                                       includeEnergy, groups);
    }
    return 0.0;
}
