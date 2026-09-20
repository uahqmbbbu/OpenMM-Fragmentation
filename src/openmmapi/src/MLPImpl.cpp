#include "MLPImpl.h"
#include "MLPForce.h"
#include "MLPKernel.h"

#include <openmm/Force.h>
#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/internal/ContextImpl.h>

using namespace MLP;

MLPImpl::MLPImpl(const MLPForce &owner) : owner(owner) {}

auto MLPImpl::initialize(OpenMM::ContextImpl &context) -> void {
    OpenMM::Platform &platform = context.getPlatform();

    try {
        kernel = platform.createKernel(MLPKernel::Name(), context);
        kernel.getAs<MLPKernel>().initialize(context.getSystem(), owner);
    } catch (OpenMM::OpenMMException &ex) {
        throw OpenMM::OpenMMException("MLPForce could not create kernel: " +
                                      std::string(ex.what()));
    }
}

auto MLPImpl::calcForcesAndEnergy(OpenMM::ContextImpl &context,
                                      bool includeForces, bool includeEnergy,
                                      int groups) -> double {
    if ((groups & (1 << owner.getForceGroup())) != 0) {
        return kernel.getAs<MLPKernel>().execute(context, includeForces,
                                                     includeEnergy, groups);
    }
    return 0.0;
}
