#include "ModNonbondedImpl.h"

#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/internal/ContextImpl.h>

Modify::ModNonbondedImpl::ModNonbondedImpl(const ModNonbonded &owner)
    : owner(owner) {}

auto Modify::ModNonbondedImpl::initialize(OpenMM::ContextImpl &context)
    -> void {
    const OpenMM::Platform &platform = context.getPlatform();
    try {
        kernel = platform.createKernel(ModNonbondedKernel::Name(), context);
        kernel.getAs<ModNonbondedKernel>().initialize(context.getSystem(),
                                                      owner);
    } catch (const OpenMM::OpenMMException &ex) {
        throw OpenMM::OpenMMException("ModNonbonded could not create kernel: " +
                                      std::string(ex.what()));
    }
}

auto Modify::ModNonbondedImpl::calcForcesAndEnergy(OpenMM::ContextImpl &context,
                                                   bool includeForces,
                                                   bool includeEnergy,
                                                   int groups) -> double {
    if ((groups & (1 << owner.getForceGroup())) != 0) {
        return kernel.getAs<ModNonbondedKernel>().execute(
            context, includeForces, includeEnergy, groups);
    }
    return 0.0;
}
