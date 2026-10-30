#include "ModLongRangeImpl.h"

#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/internal/ContextImpl.h>

Modify::ModLongRangeImpl::ModLongRangeImpl(const ModLongRange &owner)
    : owner(owner) {}

auto Modify::ModLongRangeImpl::initialize(OpenMM::ContextImpl &context) -> void {
    const OpenMM::Platform &platform = context.getPlatform();
    try {
        kernel = platform.createKernel(ModLongRangeKernel::Name(), context);
        kernel.getAs<ModLongRangeKernel>().initialize(context.getSystem(),
                                                      owner);
    } catch (const OpenMM::OpenMMException &ex) {
        throw OpenMM::OpenMMException("ModLongRange could not create kernel: " +
                                      std::string(ex.what()));
    }
}

auto Modify::ModLongRangeImpl::calcForcesAndEnergy(
    OpenMM::ContextImpl &context, bool includeForces, bool includeEnergy,
    int groups) -> double {
    if ((groups & (1 << owner.getForceGroup())) != 0) {
        return kernel.getAs<ModLongRangeKernel>().execute(
            context, includeForces, includeEnergy, groups);
    }
    return 0.0;
}
