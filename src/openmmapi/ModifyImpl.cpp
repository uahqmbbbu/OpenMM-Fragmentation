#include "ModifyImpl.h"

#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/internal/ContextImpl.h>

Modify::ModifyImpl::ModifyImpl(const ModifyForce &owner) : owner(owner) {}

auto Modify::ModifyImpl::initialize(OpenMM::ContextImpl &context) -> void {
    const OpenMM::Platform &platform = context.getPlatform();
    try {
        kernel = platform.createKernel(ModifyKernel::Name(), context);
        kernel.getAs<ModifyKernel>().initialize(context.getSystem(), owner);
    } catch (const OpenMM::OpenMMException &ex) {
        throw OpenMM::OpenMMException("ModifyForce could not create kernel: " +
                                      std::string(ex.what()));
    }
}

auto Modify::ModifyImpl::calcForcesAndEnergy(OpenMM::ContextImpl &context,
                                             bool includeForces,
                                             bool includeEnergy, int groups)
    -> double {
    if ((groups & (1 << owner.getForceGroup())) != 0) {
        return kernel.getAs<ModifyKernel>().execute(context, includeForces,
                                                    includeEnergy, groups);
    }
    return 0.0;
}
