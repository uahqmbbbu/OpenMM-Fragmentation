#include "CudaModifyCommon.h"

#include <openmm/OpenMMException.h>
#include <openmm/cuda/CudaPlatform.h>

auto Modify::GetCudaContext(OpenMM::ContextImpl &context)
    -> OpenMM::CudaContext & {
    const auto &data = *reinterpret_cast<OpenMM::CudaPlatform::PlatformData *>(
        context.getPlatformData());

    if (data.contexts.size() != 1) {
        throw OpenMM::OpenMMException(
            "ModifyForce CUDA kernels support exactly one CUDA context");
    }
    return *data.contexts[0];
}

auto Modify::GetCudaPrecisionDefines(const OpenMM::CudaContext &context)
    -> std::map<std::string, std::string> {
    std::map<std::string, std::string> defines;
    if (context.getUseDoublePrecision()) {
        defines["USE_DOUBLE_PRECISION"] = "1";
    }
    if (context.getUseMixedPrecision()) {
        defines["USE_MIXED_PRECISION"] = "1";
    }
    return defines;
}

auto Modify::GetCudaModifyCommonSource() -> std::string {
    return R"CUDA(
#ifdef USE_DOUBLE_PRECISION
typedef double real;
typedef double mixed;
typedef double4 real4;
#else
typedef float real;
#ifdef USE_MIXED_PRECISION
typedef double mixed;
#else
typedef float mixed;
#endif
typedef float4 real4;
#endif

__device__ inline unsigned long long modifyRealToFixedPoint(double value) {
    return static_cast<unsigned long long>(
        static_cast<long long>(value * 4294967296.0));
}

extern "C" __global__ void modifyGatherPositions(
        const real4* __restrict__ posq,
        const float4* __restrict__ posqCorrection,
        const int* __restrict__ atomMap,
        double* __restrict__ positions, int numAtoms) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numAtoms)
        return;
    const int atom = atomMap[index];
    const real4 position = posq[atom];
    double x = static_cast<double>(position.x);
    double y = static_cast<double>(position.y);
    double z = static_cast<double>(position.z);
#ifdef USE_MIXED_PRECISION
    const float4 correction = posqCorrection[atom];
    x += static_cast<double>(correction.x);
    y += static_cast<double>(correction.y);
    z += static_cast<double>(correction.z);
#endif
    positions[4*index] = x;
    positions[4*index+1] = y;
    positions[4*index+2] = z;
    positions[4*index+3] = 0.0;
}

extern "C" __global__ void modifyScatterForces(
        const double* __restrict__ inputForces,
        const int* __restrict__ atomMap,
        unsigned long long* __restrict__ forceBuffers,
        int numAtoms, int paddedNumAtoms, double scale) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numAtoms)
        return;
    const int atom = atomMap[index];
    const double fx = scale * inputForces[4*index];
    const double fy = scale * inputForces[4*index+1];
    const double fz = scale * inputForces[4*index+2];
    atomicAdd(&forceBuffers[atom], modifyRealToFixedPoint(fx));
    atomicAdd(&forceBuffers[atom+paddedNumAtoms], modifyRealToFixedPoint(fy));
    atomicAdd(&forceBuffers[atom+2*paddedNumAtoms], modifyRealToFixedPoint(fz));
}
)CUDA";
}
