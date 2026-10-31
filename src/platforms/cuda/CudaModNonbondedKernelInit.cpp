#include "CudaModNonbondedKernel.h"
#include "unit.h"

#include <algorithm>
#include <cmath>

#include <openmm/NonbondedForce.h>
#include <openmm/OpenMMException.h>

auto Modify::CudaModNonbondedKernel::extractNonbondedParameters(
    const OpenMM::System &system) -> void {
    for (int i = 0; i < system.getNumForces(); ++i) {
        if (nonbonded == nullptr) {
            nonbonded = dynamic_cast<const OpenMM::NonbondedForce *>(
                &system.getForce(i));
        }
    }
    if (nonbonded == nullptr) {
        throw OpenMM::OpenMMException(
            "ModNonbonded: no NonbondedForce found in solute System");
    }

    nb_charge.assign(N, 0.0);
    nb_sigma.assign(N, 0.0);
    nb_epsilon.assign(N, 0.0);

    amber_method = static_cast<std::uint8_t>(nonbonded->getNonbondedMethod());
    if (amber_method > 5) {
        throw OpenMM::OpenMMException(
            "ModNonbonded: unknown AMBER nonbonded method");
    }
    for (int i = 0; i < nonbonded->getNumParticles(); ++i) {
        nonbonded->getParticleParameters(i, nb_charge[i], nb_sigma[i],
                                         nb_epsilon[i]);
    }
}

auto Modify::CudaModNonbondedKernel::buildAmberMatrix() -> void {
    if (nb_i.size() != nb_j.size()) {
        throw OpenMM::OpenMMException(
            "ModNonbonded: nonbonded pair lists differ in length");
    }

    num_pairs = static_cast<int>(nb_i.size());
    const int allocation_size = std::max(num_pairs, 1);
    std::vector<int> pair_indices(2 * static_cast<std::size_t>(allocation_size),
                                  0);
    std::vector<double> qq_values(allocation_size, 0.0);
    std::vector<double> lj1_values(allocation_size, 0.0);
    std::vector<double> lj2_values(allocation_size, 0.0);
    std::vector<double> lj3_values(allocation_size, 0.0);
    std::vector<double> lj4_values(allocation_size, 0.0);

    for (std::size_t k = 0; k < num_pairs; ++k) {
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

        const double pair_epsilon = std::sqrt(nb_epsilon[i] * nb_epsilon[j]);
        const double pair_sigma = 0.5 * (nb_sigma[i] + nb_sigma[j]);
        const double sigma2 = pair_sigma * pair_sigma;
        const double sigma6 = sigma2 * sigma2 * sigma2;
        const double sigma12 = sigma6 * sigma6;

        qq_values[k] = nb_charge[i] * nb_charge[j] * unit::HATREE2KJ /
                       unit::NANOMETER2BOHR;
        lj1_values[k] = 48.0 * pair_epsilon * sigma12;
        lj2_values[k] = 24.0 * pair_epsilon * sigma6;
        lj3_values[k] = 4.0 * pair_epsilon * sigma12;
        lj4_values[k] = 4.0 * pair_epsilon * sigma6;
    }

    pairs.initialize<int>(*cu, 2 * static_cast<std::size_t>(allocation_size),
                          "modNonbondedPairs");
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
}
