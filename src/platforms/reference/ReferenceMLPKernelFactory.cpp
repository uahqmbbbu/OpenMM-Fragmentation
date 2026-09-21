#include "ReferenceMLPKernelFactory.h"
#include "ReferenceMLPKernel.h"

#include <openmm/OpenMMException.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

using OpenMM::Platform;
using OpenMM::ReferencePlatform;

extern "C" OPENMM_EXPORT void registerPlatforms() {}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    for (int i = 0; i < Platform::getNumPlatforms(); ++i) {
        Platform &platform = Platform::getPlatform(i);
        if (dynamic_cast<ReferencePlatform *>(&platform) != nullptr) {
            OpenMM::ReferenceMLPKernelFactory *factory =
                new OpenMM::ReferenceMLPKernelFactory();
            platform.registerKernelFactory(MLP::MLPKernel::Name(),
                                           factory);
        }
    }
}

extern "C" OPENMM_EXPORT void registerReferenceMLPKernelFactories() {
    registerKernelFactories();
}

auto OpenMM::ReferenceMLPKernelFactory::createKernelImpl(
    std::string name, const Platform &platform, ContextImpl &context) const
    -> KernelImpl * {
    ReferencePlatform::PlatformData &data =
        *static_cast<ReferencePlatform::PlatformData *>(
            context.getPlatformData());
    if (name == MLP::MLPKernel::Name())
        return new MLP::ReferenceMLPKernel(name, platform);
    throw OpenMMException(
        (std::string("Tried to create kernel with illegal kernel name '") +
         name + "'")
            .c_str());
}
