#include "ReferenceModLongRangeKernel.h"
#include "nonbonded/amber.h"
#include "unit.h"

#include <cmath>

#include <openmm/NonbondedForce.h>
#include <openmm/OpenMMException.h>

auto Modify::ReferenceModLongRangeKernel::extractAmberParameters(
    const OpenMM::NonbondedForce &nonbonded) -> void {
    amber_method = static_cast<std::uint8_t>(nonbonded.getNonbondedMethod());
    for (int i = 0; i < nonbonded.getNumParticles(); ++i) {
        nonbonded.getParticleParameters(i, nb_charge[i], nb_sigma[i],
                                        nb_epsilon[i]);
    }
}

auto Modify::ReferenceModLongRangeKernel::buildAmberMatrix() -> void {
    if (nb_i.size() != nb_j.size()) {
        throw OpenMM::OpenMMException(
            "ModLongRange: nonbonded pair lists differ in length");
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
                "ModLongRange: nonbonded pair index is out of range");
        }
        if (i == j) {
            throw OpenMM::OpenMMException(
                "ModLongRange: nonbonded pair index cannot be the same");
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

auto Modify::ReferenceModLongRangeKernel::selectAmberPairFunction()
    -> AmberPairFunction {
    switch (static_cast<nonbonded::NonbondedMethod>(amber_method)) {
    case nonbonded::NonbondedMethod::NoCutoff:
    case nonbonded::NonbondedMethod::LJPME:
        return nonbonded::ComputePairAll;
    case nonbonded::NonbondedMethod::CutoffNonPeriodic:
    case nonbonded::NonbondedMethod::CutoffPeriodic:
        return nonbonded::ComputePairCutoff;
    case nonbonded::NonbondedMethod::Ewald:
    case nonbonded::NonbondedMethod::PME:
        return nonbonded::ComputePairEwaldPme;
    }
    throw OpenMM::OpenMMException(
        "ModLongRange: unknown AMBER nonbonded method");
}
