#pragma once

#include <string>
#include <utility>

#include "CudaAtomMapping.h"
#include "CudaModifyCommon.h"
#include "CudaSoluteContext.h"
#include "ModMMKernel.h"

#include <openmm/Context.h>

namespace Modify {
class CudaModMMKernel : public ModMMKernel {
  public:
    CudaModMMKernel(std::string name, const OpenMM::Platform &platform,
                    OpenMM::ContextImpl &context)
        : ModMMKernel(std::move(name), platform), cu(&GetCudaContext(context)) {
    }

    auto initialize(const OpenMM::System &system, const ModMM &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    OpenMM::CudaContext *cu{nullptr};

    CudaAtomMapping atom_map;
    OpenMM::Context *solute_context{nullptr};
    CudaSoluteContext solute;

    int N{0};
};

} // namespace Modify
