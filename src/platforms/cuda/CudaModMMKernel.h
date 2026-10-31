#pragma once

#include <string>
#include <utility>
#include <vector>

#include "CudaAtomMapping.h"
#include "CudaModifyCommon.h"
#include "CudaTransferKernels.h"
#include "ModMMKernel.h"

#include <openmm/Context.h>
#include <openmm/Vec3.h>

namespace Modify {

class CudaModMMKernel : public ModMMKernel {
  public:
    CudaModMMKernel(std::string name, const OpenMM::Platform &platform,
                    OpenMM::ContextImpl &context)
        : ModMMKernel(std::move(name), platform), cu(&GetCudaContext(context)) {}

    auto initialize(const OpenMM::System &system, const ModMM &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    OpenMM::CudaContext *cu{nullptr};
    OpenMM::Context *solute_context{nullptr};
    CudaAtomMapping atom_map;
    CudaTransferKernels transfer;
    OpenMM::CudaArray device_positions;
    OpenMM::CudaArray device_forces;

    int N{0};
    std::vector<double> packed_positions;
    std::vector<double> packed_forces;
    std::vector<OpenMM::Vec3> solute_positions;
};

} // namespace Modify
