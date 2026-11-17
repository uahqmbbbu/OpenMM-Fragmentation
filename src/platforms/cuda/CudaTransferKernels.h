#pragma once

#include "CudaAtomMapping.h"

#include <openmm/cuda/CudaArray.h>
#include <openmm/cuda/CudaContext.h>

namespace Modify {

class CudaTransferKernels {
  public:
    auto initialize(OpenMM::CudaContext &context) -> void;
    // 收集溶质坐标（double4，已扣除周期像平移）
    auto gather(OpenMM::CudaContext &context, CudaAtomMapping &atom_map,
                OpenMM::CudaArray &positions, int num_atoms) -> void;
    auto scatter(OpenMM::CudaContext &context, OpenMM::CudaArray &atom_map,
                 OpenMM::CudaArray &forces, int num_atoms, double scale)
        -> void;

  private:
    CUmodule module{nullptr};
    CUfunction gather_kernel{nullptr};
    CUfunction scatter_kernel{nullptr};
};

} // namespace Modify
