#ifndef OPENMM_MLPKERNEL_H_
#define OPENMM_MLPKERNEL_H_

#include "MLPForce.h"

#include <openmm/KernelImpl.h>
#include <openmm/Platform.h>
#include <openmm/System.h>

namespace MLP {
// MLPForce 的抽象内核基类。
// 定义了所有平台（Reference, Cuda, OpenCL）必须实现的纯虚函数。
class MLPKernel : public OpenMM::KernelImpl {
  public:
    static std::string Name() { return "MLPForce"; }

    MLPKernel(std::string name, const OpenMM::Platform &platform)
        : KernelImpl(name, platform) {}
    ~MLPKernel() override = default;

    virtual auto initialize(const OpenMM::System &system,
                            const MLPForce &force) -> void = 0;

    virtual auto execute(OpenMM::ContextImpl &context, bool includeForces,
                         bool includeEnergy, int groups) -> double = 0;
};
} // namespace MLP

#endif // OPENMM_MLPKERNEL_H_
