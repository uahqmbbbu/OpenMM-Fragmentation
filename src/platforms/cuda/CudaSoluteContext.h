#pragma once

#include <vector>

#include "CudaAtomMapping.h"
#include "CudaTransferKernels.h"

#include <openmm/Context.h>
#include <openmm/Vec3.h>
#include <openmm/cuda/CudaArray.h>
#include <openmm/cuda/CudaContext.h>
#include <openmm/internal/ContextImpl.h>

namespace Modify {

// ModMM 与 ModAmoeba 共用的 CUDA 溶质 Context 读写：
// 从 full Context 取溶质坐标并设置到溶质 Context，再把溶质 Context 的力
// 按比例累加回 full 原子。溶质 Context 可在 Reference 或另一张卡上
class CudaSoluteContext {
  public:
    auto initialize(OpenMM::CudaContext &context, int num_atoms) -> void;

    // 调用前 full 的 CUDA Context 须为当前 Context；返回后当前 Context
    // 可能已被溶质 Context 切换
    auto setPositions(OpenMM::ContextImpl &full_context,
                      CudaAtomMapping &atom_map,
                      OpenMM::Context &solute_context) -> void;

    // 内部先 setAsCurrent，force 按溶质编号
    auto addForces(CudaAtomMapping &atom_map,
                   const std::vector<OpenMM::Vec3> &forces, double scale)
        -> void;

  private:
    OpenMM::CudaContext *cu{nullptr};
    CudaTransferKernels transfer;

    int N{0};
    std::vector<OpenMM::Vec3> positions;
    std::vector<double> packed_positions;
    std::vector<double> packed_forces;
    OpenMM::CudaArray device_positions;
    OpenMM::CudaArray device_forces;
};

} // namespace Modify
