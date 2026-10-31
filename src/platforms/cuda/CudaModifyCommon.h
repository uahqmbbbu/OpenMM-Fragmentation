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

} // namespace Modify
