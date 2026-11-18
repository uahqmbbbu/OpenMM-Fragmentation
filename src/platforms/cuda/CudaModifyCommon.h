#pragma once

#include <string>

#include <openmm/cuda/CudaContext.h>
#include <openmm/internal/ContextImpl.h>

namespace Modify {

auto GetCudaContext(OpenMM::ContextImpl &context) -> OpenMM::CudaContext &;
auto GetCudaModifyCommonSource() -> std::string;

// 周期盒向量，按值作为 kernel 参数传给 modifyUnwrapPosition
struct CudaBoxVectors {
    double4 a;
    double4 b;
    double4 c;
};
auto GetCudaBoxVectors(const OpenMM::CudaContext &context) -> CudaBoxVectors;

} // namespace Modify
