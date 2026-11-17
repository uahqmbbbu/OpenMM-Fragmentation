#include <algorithm>
#include <iostream>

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
        int numPairs, int paddedNumAtoms, double cutoffSquared,
        int amberMethod, int includeForces, int includeEnergy,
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
        const real cutsq = static_cast<real>(cutoffSquared);
        const bool cutoffCoulomb = amberMethod == 1 || amberMethod == 2;
        const bool cutoffVdw = amberMethod >= 1 && amberMethod <= 4;

        real energy = 0.0;
        real fx = 0.0;
        real fy = 0.0;
        real fz = 0.0;
        if (!cutoffCoulomb || r2 <= cutsq) {
            const real coulombEnergy = qq[index]*sqrt(r2inv);
            const real scale = coulombEnergy*r2inv;
            energy += coulombEnergy;
            fx += scale*rx;
            fy += scale*ry;
            fz += scale*rz;
        }
        if (!cutoffVdw || r2 <= cutsq) {
            energy += r6inv*(lj3[index]*r6inv-lj4[index]);
            const real scale = r6inv*(lj1[index]*r6inv-lj2[index])*r2inv;
            fx += scale*rx;
            fy += scale*ry;
            fz += scale*rz;
        }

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

} // namespace

auto Modify::CudaModNonbondedKernel::initialize(const OpenMM::System &system,
                                                const ModNonbonded &force)
    -> void {
    (void)system;
    atom_map.initialize(*cu, force.getSoluteToFull());
    const auto &solute_system = force.getSoluteSystem();

    N = solute_system.getNumParticles();
    nb_i = force.getNonbondedI();
    nb_j = force.getNonbondedJ();

    const double cutoff = force.getCutoff();
    if (cutoff <= 0.0) {
        throw OpenMM::OpenMMException("ModNonbonded: cutoff must be positive");
    }
    if (cutoff < 0.8) {
        std::cerr << "ModNonbonded: warning: cutoff below 0.8 nm may be too "
                     "small (Coulomb: "
                  << cutoff << " nm, vdW: " << cutoff << " nm)" << std::endl;
    }
    cutsq = cutoff * cutoff;

    extractNonbondedParameters(solute_system);
    buildAmberMatrix();

    module =
        cu->createModule(GetCudaModifyCommonSource() + GetPairKernelSource(),
                         GetCudaPrecisionDefines(*cu));
    pair_kernel = cu->getKernel(module, "computeModNonbondedPairs");
}

auto Modify::CudaModNonbondedKernel::execute(OpenMM::ContextImpl &context,
                                             bool includeForces,
                                             bool includeEnergy, int)
    -> double {
    (void)context;

    if (num_pairs == 0 || (!includeForces && !includeEnergy)) { return 0.0; }

    int padded_num_atoms = cu->getPaddedNumAtoms();
    int method = amber_method;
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
                    &cutsq,
                    &method,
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
