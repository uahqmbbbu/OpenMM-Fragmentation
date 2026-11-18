#include <algorithm>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>

#include "CudaModNonbondedKernel.h"

#include <openmm/OpenMMException.h>

namespace {

constexpr int thread_block_size = 128;

auto GetPairKernelSource() -> std::string {
    return R"CUDA(
__device__ inline void modifyAddPairForce(
        int atom, double fx, double fy, double fz,
        unsigned long long* forceBuffers, int paddedNumAtoms) {
    atomicAdd(&forceBuffers[atom], modifyRealToFixedPoint(fx));
    atomicAdd(&forceBuffers[atom+paddedNumAtoms], modifyRealToFixedPoint(fy));
    atomicAdd(&forceBuffers[atom+2*paddedNumAtoms], modifyRealToFixedPoint(fz));
}

extern "C" __global__ void computeModNonbondedPairs(
        unsigned long long* __restrict__ forceBuffers,
        mixed* __restrict__ energyBuffer,
        const real4* __restrict__ posq,
        const int* __restrict__ atomMap,
        const int* __restrict__ cellOffsets,
        const int2* __restrict__ pairIndices,
        const real* __restrict__ qq,
        const real* __restrict__ lj1,
        const real* __restrict__ lj2,
        const real* __restrict__ lj3,
        const real* __restrict__ lj4,
        int numPairs, int paddedNumAtoms, int includeForces, int includeEnergy,
        double4 boxA, double4 boxB, double4 boxC) {
    const int threadIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    real threadEnergy = 0.0;
    for (int index = threadIndex; index < numPairs; index += stride) {
        const int2 pair = pairIndices[index];
        const int fullI = atomMap[pair.x];
        const int fullJ = atomMap[pair.y];
        const real4 rawI = posq[fullI];
        const real4 rawJ = posq[fullJ];
        // 两端可能属于不同分子，被 OpenMM 平移到不同的周期像
        const double3 positionI = modifyUnwrapPosition(
            rawI.x, rawI.y, rawI.z, cellOffsets, pair.x, boxA, boxB, boxC);
        const double3 positionJ = modifyUnwrapPosition(
            rawJ.x, rawJ.y, rawJ.z, cellOffsets, pair.y, boxA, boxB, boxC);
        const real rx = (real) (positionI.x - positionJ.x);
        const real ry = (real) (positionI.y - positionJ.y);
        const real rz = (real) (positionI.z - positionJ.z);
        const real r2 = rx*rx + ry*ry + rz*rz;
        const real r2inv = 1.0/r2;
        const real r6inv = r2inv*r2inv*r2inv;

        real energy = 0.0;
        real scale = 0.0;
        // 计算形式由溶质 NonbondedForce 的 NonbondedMethod 决定，见
        // ModNonbondedSetup.h；与 ReferenceModNonbondedKernel 逐项对应
#ifdef COULOMB_REACTION_FIELD
        if (r2 <= (real) CUTOFF_SQ) {
            const real rInv = sqrt(r2inv);
            energy += qq[index]*(rInv + (real) KRF*r2 - (real) CRF);
            scale += qq[index]*(rInv - 2*(real) KRF*r2)*r2inv;
        }
#else
        {
            const real coulombEnergy = qq[index]*sqrt(r2inv);
            energy += coulombEnergy;
            scale += coulombEnergy*r2inv;
        }
#endif
#ifdef VDW_CUTOFF
        if (r2 <= (real) CUTOFF_SQ) {
#else
        {
#endif
            real vdwEnergy = r6inv*(lj3[index]*r6inv-lj4[index]);
            real vdwScale = r6inv*(lj1[index]*r6inv-lj2[index])*r2inv;
#ifdef USE_SWITCH
            const real r = sqrt(r2);
            if (r > (real) SWITCH_DISTANCE) {
                const real t = (r - (real) SWITCH_DISTANCE)/(real) SWITCH_WIDTH;
                const real s = 1 + t*t*t*(-10 + t*(15 - t*6));
                const real ds = t*t*(-30 + t*(60 - t*30))/(real) SWITCH_WIDTH;
                vdwScale = s*vdwScale - vdwEnergy*ds/r;
                vdwEnergy *= s;
            }
#endif
            energy += vdwEnergy;
            scale += vdwScale;
        }
        const real fx = scale*rx;
        const real fy = scale*ry;
        const real fz = scale*rz;

        if (includeForces) {
            modifyAddPairForce(fullI, fx, fy, fz, forceBuffers, paddedNumAtoms);
            modifyAddPairForce(fullJ, -fx, -fy, -fz, forceBuffers, paddedNumAtoms);
        }
        threadEnergy += energy;
    }
    if (includeEnergy && threadIndex < numPairs)
        energyBuffer[threadIndex] += threadEnergy;
}
)CUDA";
}

auto ToString(double value) -> std::string {
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

auto GetPairDefines(const Modify::amber::Setup &setup)
    -> std::map<std::string, std::string> {
    std::map<std::string, std::string> defines;
    defines["CUTOFF_SQ"] = ToString(setup.cutoff_sq);
    if (setup.coulomb == Modify::amber::CoulombKind::ReactionField) {
        defines["COULOMB_REACTION_FIELD"] = "1";
        defines["KRF"] = ToString(setup.krf);
        defines["CRF"] = ToString(setup.crf);
    }
    if (setup.vdw == Modify::amber::VdwKind::Cutoff) {
        defines["VDW_CUTOFF"] = "1";
        if (setup.use_switch) {
            defines["USE_SWITCH"] = "1";
            defines["SWITCH_DISTANCE"] = ToString(setup.switch_distance);
            defines["SWITCH_WIDTH"] =
                ToString(setup.cutoff - setup.switch_distance);
        }
    }
    return defines;
}

} // namespace

auto Modify::CudaModNonbondedKernel::initialize(const OpenMM::System &system,
                                                const ModNonbonded &force)
    -> void {
    const auto setup = amber::LoadSetup(system, force);
    atom_map.initialize(*cu, setup.solute_to_full);
    uploadPairs(setup);
    module =
        cu->createModule(GetCudaModifyCommonSource() + GetPairKernelSource(),
                         GetPairDefines(setup));
    pair_kernel = cu->getKernel(module, "computeModNonbondedPairs");
}

auto Modify::CudaModNonbondedKernel::execute(OpenMM::ContextImpl &context,
                                             bool includeForces,
                                             bool includeEnergy, int)
    -> double {
    (void)context;
    cu->setAsCurrent();

    if (num_pairs == 0 || (!includeForces && !includeEnergy)) { return 0.0; }

    int padded_num_atoms = cu->getPaddedNumAtoms();
    int include_forces = includeForces ? 1 : 0;
    int include_energy = includeEnergy ? 1 : 0;
    auto &cell_offsets = atom_map.updateCellOffsets();
    auto box = GetCudaBoxVectors(*cu);
    void *args[] = {&cu->getForce().getDevicePointer(),
                    &cu->getEnergyBuffer().getDevicePointer(),
                    &cu->getPosq().getDevicePointer(),
                    &atom_map.getDeviceArray().getDevicePointer(),
                    &cell_offsets.getDevicePointer(),
                    &pairs.getDevicePointer(),
                    &qq.getDevicePointer(),
                    &lj1.getDevicePointer(),
                    &lj2.getDevicePointer(),
                    &lj3.getDevicePointer(),
                    &lj4.getDevicePointer(),
                    &num_pairs,
                    &padded_num_atoms,
                    &include_forces,
                    &include_energy,
                    &box.a,
                    &box.b,
                    &box.c};

    const int energy_work_units =
        static_cast<int>(cu->getEnergyBuffer().getSize()) / thread_block_size *
        thread_block_size;
    const int work_units = std::min(num_pairs, energy_work_units);

    cu->executeKernel(pair_kernel, args, work_units, thread_block_size);
    return 0.0;
}
