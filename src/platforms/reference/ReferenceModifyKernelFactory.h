#pragma once

#include <openmm/KernelFactory.h>

namespace OpenMM {
class ReferenceModifyKernelFactory : public KernelFactory {
  public:
    auto createKernelImpl(std::string name, const Platform &platform,
                          ContextImpl &context) const -> KernelImpl * override;
};
} // namespace OpenMM
