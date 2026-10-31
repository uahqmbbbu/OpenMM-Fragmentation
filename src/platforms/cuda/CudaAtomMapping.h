#pragma once

#include <vector>

#include <openmm/cuda/CudaArray.h>
#include <openmm/cuda/CudaContext.h>

namespace Modify {

class CudaAtomMappingReorderListener;

class CudaAtomMapping {
  public:
    auto initialize(OpenMM::CudaContext &context,
                    std::vector<int> solute_to_full) -> void;
    auto getDeviceArray() -> OpenMM::CudaArray & { return device_map; }

  private:
    OpenMM::CudaContext *cu{nullptr};
    std::vector<int> solute_to_full;

    OpenMM::CudaArray device_map;
    auto uploadMapping() -> void;

    friend class CudaAtomMappingReorderListener;
};

} // namespace Modify
