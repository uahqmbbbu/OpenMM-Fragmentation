#include <string>
#include <utility>

#include "CudaModAmoebaKernel.h"
#include "CudaModMLPKernel.h"
#include "CudaModMMKernel.h"
#include "CudaModNonbondedKernel.h"
#include "CudaModifyKernelFactory.h"

#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/cuda/CudaPlatform.h>

extern "C" void registerCudaModifyKernelFactories() {
    for (int i = 0; i < OpenMM::Platform::getNumPlatforms(); ++i) {
        OpenMM::Platform &platform = OpenMM::Platform::getPlatform(i);
        if (dynamic_cast<OpenMM::CudaPlatform *>(&platform) != nullptr) {
            platform.registerKernelFactory(
                Modify::ModMMKernel::Name(),
                new OpenMM::CudaModifyKernelFactory());
            platform.registerKernelFactory(
                Modify::ModMLPKernel::Name(),
                new OpenMM::CudaModifyKernelFactory());
            platform.registerKernelFactory(
                Modify::ModNonbondedKernel::Name(),
                new OpenMM::CudaModifyKernelFactory());
            platform.registerKernelFactory(
                Modify::ModAmoebaKernel::Name(),
                new OpenMM::CudaModifyKernelFactory());
        }
    }
}

auto OpenMM::CudaModifyKernelFactory::createKernelImpl(
    std::string name, const Platform &platform, ContextImpl &context) const
    -> KernelImpl * {
    if (name == Modify::ModMMKernel::Name()) {
        return new Modify::CudaModMMKernel(std::move(name), platform, context);
    }
    if (name == Modify::ModMLPKernel::Name()) {
        return new Modify::CudaModMLPKernel(std::move(name), platform, context);
    }
    if (name == Modify::ModNonbondedKernel::Name()) {
        return new Modify::CudaModNonbondedKernel(std::move(name), platform,
                                                  context);
    }
    if (name == Modify::ModAmoebaKernel::Name()) {
        return new Modify::CudaModAmoebaKernel(std::move(name), platform,
                                               context);
    }
    throw OpenMMException("Tried to create kernel with illegal kernel name '" +
                          name + "'");
}
