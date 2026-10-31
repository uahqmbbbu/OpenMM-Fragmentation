#include "ReferenceModNonbondedKernel.h"
#include "unit.h"

#include <cmath>

#include <openmm/NonbondedForce.h>
#include <openmm/OpenMMException.h>

auto Modify::ReferenceModNonbondedKernel::extractNonbondedParameters(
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

auto Modify::ReferenceModNonbondedKernel::buildAmberMatrix() -> void {
    if (nb_i.size() != nb_j.size()) {
        throw OpenMM::OpenMMException(
            "ModNonbonded: nonbonded pair lists differ in length");
    }

    const std::size_t num_pairs = nb_i.size();
    qq.resize(num_pairs);
    lj1.resize(num_pairs);
    lj2.resize(num_pairs);
    lj3.resize(num_pairs);
    lj4.resize(num_pairs);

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

        const double epsilon = std::sqrt(nb_epsilon[i] * nb_epsilon[j]);
        const double sigma = 0.5 * (nb_sigma[i] + nb_sigma[j]);
        const double sigma2 = sigma * sigma;
        const double sigma6 = sigma2 * sigma2 * sigma2;
        const double sigma12 = sigma6 * sigma6;

        qq[k] = nb_charge[i] * nb_charge[j] * unit::HATREE2KJ /
                unit::NANOMETER2BOHR;
        lj1[k] = 48.0 * epsilon * sigma12;
        lj2[k] = 24.0 * epsilon * sigma6;
        lj3[k] = 4.0 * epsilon * sigma12;
        lj4[k] = 4.0 * epsilon * sigma6;
    }
}

auto Modify::ReferenceModNonbondedKernel::selectAmberPairFunction()
    -> AmberPairFunction {
    switch (static_cast<NonbondedMethod>(amber_method)) {
    case NonbondedMethod::NoCutoff:
    case NonbondedMethod::LJPME:
        return ComputePairAll;
    case NonbondedMethod::CutoffNonPeriodic:
    case NonbondedMethod::CutoffPeriodic:
        return ComputePairCutoff;
    case NonbondedMethod::Ewald:
    case NonbondedMethod::PME:
        return ComputePairEwaldPme;
    }
    throw OpenMM::OpenMMException(
        "ModNonbonded: unknown AMBER nonbonded method");
}
