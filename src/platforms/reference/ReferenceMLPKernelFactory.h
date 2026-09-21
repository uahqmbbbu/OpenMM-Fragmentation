#pragma once
#ifndef OPENMM_REFERENCE_MLPKERNEL_FACTORY_H_
#define OPENMM_REFERENCE_MLPKERNEL_FACTORY_H_

#include <openmm/KernelFactory.h>
#include <openmm/KernelImpl.h>

namespace OpenMM {
// This KernelFactory creates eegmfcc kernels for ReferencePlatform.
class ReferenceMLPKernelFactory : public KernelFactory {
  public:
    auto createKernelImpl(std::string name, const Platform &platform,
                          ContextImpl &context) const -> KernelImpl * override;
};
} // namespace OpenMM

#endif
