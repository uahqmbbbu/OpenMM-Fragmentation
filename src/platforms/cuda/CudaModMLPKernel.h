#pragma once

#include <string>
#include <utility>
#include <vector>

#include "CudaAtomMapping.h"
#include "CudaModifyCommon.h"
#include "CudaTransferKernels.h"
#include "ModMLPKernel.h"
#include "ipc/shm_channel.h"

#include <openmm/Vec3.h>

namespace Modify {
class CudaModMLPKernel : public ModMLPKernel {
  public:
    CudaModMLPKernel(std::string name, const OpenMM::Platform &platform,
                     OpenMM::ContextImpl &context)
        : ModMLPKernel(std::move(name), platform),
          cu(&GetCudaContext(context)) {}

    auto initialize(const OpenMM::System &system, const ModMLP &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    OpenMM::CudaContext *cu{nullptr};
    CudaTransferKernels transfer;

    CudaAtomMapping atom_map;
    MLPipc::Channel *channel{nullptr};
    long timeout_ms{300000};

    int N{0};
    std::vector<OpenMM::Vec3> solute_positions;
    std::vector<double> packed_positions;
    std::vector<double> packed_forces;
    OpenMM::CudaArray device_positions;
    OpenMM::CudaArray device_forces;
};

} // namespace Modify
