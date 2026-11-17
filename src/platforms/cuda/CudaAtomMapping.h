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

    // 溶质原子的周期像平移量 int[3N]（按溶质编号），每次 execute 前调用。
    // OpenMM 重排原子时会把每个分子单独平移回盒内并记入 posCellOffsets；
    // setPositions 会清零 posCellOffsets 却不一定触发重排监听，
    // 因此每次都与主机端的 posCellOffsets 比较，变化时才上传。
    auto updateCellOffsets() -> OpenMM::CudaArray &;

  private:
    OpenMM::CudaContext *cu{nullptr};
    std::vector<int> solute_to_full;
    std::vector<int> solute_to_device;

    OpenMM::CudaArray device_map;
    auto uploadMapping() -> void;

    std::vector<int> cell_offsets;
    OpenMM::CudaArray device_cell_offsets;

    friend class CudaAtomMappingReorderListener;
};

} // namespace Modify
