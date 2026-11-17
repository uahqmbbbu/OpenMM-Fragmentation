#pragma once

#include <map>
#include <string>

#include <openmm/cuda/CudaContext.h>
#include <openmm/internal/ContextImpl.h>

namespace Modify {

auto GetCudaContext(OpenMM::ContextImpl &context) -> OpenMM::CudaContext &;
auto GetCudaPrecisionDefines(const OpenMM::CudaContext &context)
    -> std::map<std::string, std::string>;
auto GetCudaModifyCommonSource() -> std::string;

// 周期盒向量，按值作为 kernel 参数传给 modifyUnwrapPosition
struct CudaBoxVectors {
    double4 a;
    double4 b;
    double4 c;
};
auto GetCudaBoxVectors(const OpenMM::CudaContext &context) -> CudaBoxVectors;

} // namespace Modify
