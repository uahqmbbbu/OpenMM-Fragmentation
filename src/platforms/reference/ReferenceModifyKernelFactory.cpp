#include <string>
#include <utility>

#include "ReferenceModLongRangeKernel.h"
#include "ReferenceModMLPKernel.h"
#include "ReferenceModMMKernel.h"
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
                Modify::ModLongRangeKernel::Name(),
                new OpenMM::ReferenceModifyKernelFactory());
        }
    }
}

auto OpenMM::ReferenceModifyKernelFactory::createKernelImpl(
    std::string name, const Platform &platform, ContextImpl &context) const
    -> KernelImpl * {
    if (name == Modify::ModMMKernel::Name()) {
        return new Modify::ReferenceModMMKernel(std::move(name), platform);
    }
    if (name == Modify::ModMLPKernel::Name()) {
        return new Modify::ReferenceModMLPKernel(std::move(name), platform);
    }
    if (name == Modify::ModLongRangeKernel::Name()) {
        return new Modify::ReferenceModLongRangeKernel(std::move(name),
                                                       platform);
    }
    throw OpenMMException("Tried to create kernel with illegal kernel name '" +
                          name + "'");
}
