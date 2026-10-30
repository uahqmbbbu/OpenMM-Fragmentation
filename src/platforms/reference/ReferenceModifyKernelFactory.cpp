#include <string>
#include <utility>

#include "ReferenceModAmoebaKernel.h"
#include "ReferenceModMLPKernel.h"
#include "ReferenceModMMKernel.h"
#include "ReferenceModNonbondedKernel.h"
#include "ReferenceModifyKernelFactory.h"

#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/reference/ReferencePlatform.h>

extern "C" void registerReferenceModifyKernelFactories() {
    for (int i = 0; i < OpenMM::Platform::getNumPlatforms(); ++i) {
        OpenMM::Platform &platform = OpenMM::Platform::getPlatform(i);
        if (dynamic_cast<OpenMM::ReferencePlatform *>(&platform) != nullptr) {
            platform.registerKernelFactory(
                Modify::ModMMKernel::Name(),
                new OpenMM::ReferenceModifyKernelFactory());
            platform.registerKernelFactory(
                Modify::ModMLPKernel::Name(),
                new OpenMM::ReferenceModifyKernelFactory());
            platform.registerKernelFactory(
                Modify::ModNonbondedKernel::Name(),
                new OpenMM::ReferenceModifyKernelFactory());
            platform.registerKernelFactory(
                Modify::ModAmoebaKernel::Name(),
                new OpenMM::ReferenceModifyKernelFactory());
        }
    }
}

auto OpenMM::ReferenceModifyKernelFactory::createKernelImpl(
    std::string name, const Platform &platform, ContextImpl &context) const
    -> KernelImpl * {
    (void)context;
    if (name == Modify::ModMMKernel::Name()) {
        return new Modify::ReferenceModMMKernel(std::move(name), platform);
    }
    if (name == Modify::ModMLPKernel::Name()) {
        return new Modify::ReferenceModMLPKernel(std::move(name), platform);
    }
    if (name == Modify::ModNonbondedKernel::Name()) {
        return new Modify::ReferenceModNonbondedKernel(std::move(name),
                                                       platform);
    }
    if (name == Modify::ModAmoebaKernel::Name()) {
        return new Modify::ReferenceModAmoebaKernel(std::move(name), platform);
    }
    throw OpenMMException("Tried to create kernel with illegal kernel name '" +
                          name + "'");
}
