#include "ReferenceModifyKernelFactory.h"
#include "ReferenceModifyKernel.h"

#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/reference/ReferencePlatform.h>

#include <string>
#include <utility>

extern "C" void registerReferenceModifyKernelFactories() {
    for (int i = 0; i < OpenMM::Platform::getNumPlatforms(); ++i) {
        OpenMM::Platform &platform = OpenMM::Platform::getPlatform(i);
        if (dynamic_cast<OpenMM::ReferencePlatform *>(&platform) != nullptr) {
            platform.registerKernelFactory(
                Modify::ModifyKernel::Name(),
                new OpenMM::ReferenceModifyKernelFactory());
        }
    }
}

auto OpenMM::ReferenceModifyKernelFactory::createKernelImpl(
    std::string name, const Platform &platform, ContextImpl &context) const
    -> KernelImpl * {
    if (name == Modify::ModifyKernel::Name()) {
        return new Modify::ReferenceModifyKernel(std::move(name), platform);
    }
    throw OpenMMException("Tried to create kernel with illegal kernel name '" +
                          name + "'");
}
