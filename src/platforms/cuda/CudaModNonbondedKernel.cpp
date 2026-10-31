#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include "CudaModNonbondedKernel.h"
#include "unit.h"

#include <openmm/NonbondedForce.h>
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
        const int2* __restrict__ pairIndices,
        const real* __restrict__ qq,
        const real* __restrict__ lj1,
        const real* __restrict__ lj2,
        const real* __restrict__ lj3,
        const real* __restrict__ lj4,
        int numPairs, int paddedNumAtoms, double cutoffSquared,
        int amberMethod, int includeForces, int includeEnergy) {
    const int threadIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    real threadEnergy = 0.0;
    for (int index = threadIndex; index < numPairs; index += stride) {
        const int2 pair = pairIndices[index];
        const int fullI = atomMap[pair.x];
        const int fullJ = atomMap[pair.y];
        const real4 positionI = posq[fullI];
        const real4 positionJ = posq[fullJ];
        const real rx = positionI.x - positionJ.x;
        const real ry = positionI.y - positionJ.y;
        const real rz = positionI.z - positionJ.z;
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
    const auto &solute_system = force.getSoluteSystem();

    N = solute_system.getNumParticles();
    atom_map.initialize(*cu, force.getSoluteToFull());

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

    const OpenMM::NonbondedForce *nonbonded = nullptr;
    for (int i = 0; i < solute_system.getNumForces(); ++i) {
        if (nonbonded == nullptr) {
            nonbonded = dynamic_cast<const OpenMM::NonbondedForce *>(
                &solute_system.getForce(i));
        }
    }
    if (nonbonded == nullptr) {
        throw OpenMM::OpenMMException(
            "ModNonbonded: no NonbondedForce found in solute System");
    }

    std::vector<double> charge(N, 0.0);
    std::vector<double> sigma(N, 0.0);
    std::vector<double> epsilon(N, 0.0);
    amber_method = static_cast<std::uint8_t>(nonbonded->getNonbondedMethod());
    if (amber_method > 5) {
        throw OpenMM::OpenMMException(
            "ModNonbonded: unknown AMBER nonbonded method");
    }
    for (int i = 0; i < nonbonded->getNumParticles(); ++i) {
        nonbonded->getParticleParameters(i, charge[i], sigma[i], epsilon[i]);
    }

    const auto &nb_i = force.getNonbondedI();
    const auto &nb_j = force.getNonbondedJ();
    if (nb_i.size() != nb_j.size()) {
        throw OpenMM::OpenMMException(
            "ModNonbonded: nonbonded pair lists differ in length");
    }
    num_pairs = static_cast<int>(nb_i.size());
    const int allocation_size = std::max(num_pairs, 1);
    std::vector<int> pair_indices(2 * allocation_size, 0);
    std::vector<double> qq_values(allocation_size, 0.0);
    std::vector<double> lj1_values(allocation_size, 0.0);
    std::vector<double> lj2_values(allocation_size, 0.0);
    std::vector<double> lj3_values(allocation_size, 0.0);
    std::vector<double> lj4_values(allocation_size, 0.0);

    for (int k = 0; k < num_pairs; ++k) {
        const int i = nb_i[k];
        const int j = nb_j[k];
        if (i < 0 || j < 0 || i >= N || j >= N) {
            throw OpenMM::OpenMMException(
                "ModNonbonded: nonbonded pair index is out of range");
        }
        if (i == j) {
            throw OpenMM::OpenMMException(
                "ModNonbonded: nonbonded pair index cannot be the same");
        }
        pair_indices[2 * k] = i;
        pair_indices[2 * k + 1] = j;

        const double pair_epsilon = std::sqrt(epsilon[i] * epsilon[j]);
        const double pair_sigma = 0.5 * (sigma[i] + sigma[j]);
        const double sigma2 = pair_sigma * pair_sigma;
        const double sigma6 = sigma2 * sigma2 * sigma2;
        const double sigma12 = sigma6 * sigma6;
        qq_values[k] =
            charge[i] * charge[j] * unit::HATREE2KJ / unit::NANOMETER2BOHR;
        lj1_values[k] = 48.0 * pair_epsilon * sigma12;
        lj2_values[k] = 24.0 * pair_epsilon * sigma6;
        lj3_values[k] = 4.0 * pair_epsilon * sigma12;
        lj4_values[k] = 4.0 * pair_epsilon * sigma6;
    }

    pairs.initialize<int>(*cu, 2 * allocation_size, "modNonbondedPairs");
    const int real_size =
        cu->getUseDoublePrecision() ? sizeof(double) : sizeof(float);
    qq.initialize(*cu, allocation_size, real_size, "modNonbondedQq");
    lj1.initialize(*cu, allocation_size, real_size, "modNonbondedLj1");
    lj2.initialize(*cu, allocation_size, real_size, "modNonbondedLj2");
    lj3.initialize(*cu, allocation_size, real_size, "modNonbondedLj3");
    lj4.initialize(*cu, allocation_size, real_size, "modNonbondedLj4");
    pairs.upload(pair_indices);
    qq.upload(qq_values, true);
    lj1.upload(lj1_values, true);
    lj2.upload(lj2_values, true);
    lj3.upload(lj3_values, true);
    lj4.upload(lj4_values, true);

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
    void *args[] = {&cu->getForce().getDevicePointer(),
                    &cu->getEnergyBuffer().getDevicePointer(),
                    &cu->getPosq().getDevicePointer(),
                    &atom_map.getDeviceArray().getDevicePointer(),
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
                    &include_energy};
    const int energy_work_units =
        static_cast<int>(cu->getEnergyBuffer().getSize()) / thread_block_size *
        thread_block_size;
    const int work_units = std::min(num_pairs, energy_work_units);
    cu->executeKernel(pair_kernel, args, work_units, thread_block_size);
    return 0.0;
}
