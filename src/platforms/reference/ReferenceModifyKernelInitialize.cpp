#include "ReferenceModifyKernel.h"

#include <cmath>

#include "unit.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/NonbondedForce.h>
#include <openmm/OpenMMException.h>

auto Modify::ReferenceModifyKernel::extractNonbondedParameters(
    const OpenMM::System &system) -> void {

    for (int i = 0; i < system.getNumForces(); ++i) {
        const auto &force = system.getForce(i);
        if (amber_nonbonded == nullptr) {
            amber_nonbonded =
                dynamic_cast<const OpenMM::NonbondedForce *>(&force);
        }
        if (amoeba_multipole == nullptr) {
            amoeba_multipole =
                dynamic_cast<const OpenMM::AmoebaMultipoleForce *>(&force);
        }
        if (amoeba_vdw == nullptr) {
            amoeba_vdw = dynamic_cast<const OpenMM::AmoebaVdwForce *>(&force);
        }
    }

    use_amoeba = (amoeba_multipole != nullptr && amoeba_vdw != nullptr);

    if (!use_amoeba && amber_nonbonded == nullptr) {
        throw OpenMM::OpenMMException(
            "ModifyForce: no supported nonbonded force found");
    }

    const auto num_particles =
        static_cast<std::size_t>(system.getNumParticles());
    nb_charge.assign(num_particles, 0.0);
    nb_dipole.assign(num_particles, std::vector<double>(3, 0.0));
    nb_quadrupole.assign(num_particles, std::vector<double>(9, 0.0));
    nb_sigma.assign(num_particles, 0.0);
    nb_epsilon.assign(num_particles, 0.0);

    if (use_amoeba) {
        extractAmoebaParameters(*amoeba_multipole, *amoeba_vdw);
    } else {
        extractAmberParameters(*amber_nonbonded);
    }
}

auto Modify::ReferenceModifyKernel::extractAmberParameters(
    const OpenMM::NonbondedForce &nonbonded) -> void {
    if (nonbonded.getNumParticles() != static_cast<int>(nb_charge.size())) {
        throw OpenMM::OpenMMException(
            "ModifyForce: NonbondedForce particle count mismatch");
    }

    amber_method = static_cast<int>(nonbonded.getNonbondedMethod());
    for (int i = 0; i < nonbonded.getNumParticles(); ++i) {
        nonbonded.getParticleParameters(i, nb_charge[i], nb_sigma[i],
                                        nb_epsilon[i]);
    }
}

auto Modify::ReferenceModifyKernel::extractAmoebaParameters(
    const OpenMM::AmoebaMultipoleForce &multipole,
    const OpenMM::AmoebaVdwForce &vdw) -> void {
    if (multipole.getNumMultipoles() != static_cast<int>(nb_charge.size()) ||
        vdw.getNumParticles() != static_cast<int>(nb_charge.size())) {
        throw OpenMM::OpenMMException(
            "ModifyForce: AMOEBA particle count mismatch");
    }

    for (int i = 0; i < multipole.getNumMultipoles(); ++i) {
        int axis_type, atom_z, atom_x, atom_y;
        double thole, damping_factor, polarity;
        multipole.getMultipoleParameters(
            i, nb_charge[i], nb_dipole[i], nb_quadrupole[i], axis_type, atom_z,
            atom_x, atom_y, thole, damping_factor, polarity);

        int parent_index, type_index;
        double sigma, epsilon, reduction_factor, scale_factor;
        bool is_alchemical;
        vdw.getParticleParameters(i, parent_index, sigma, epsilon,
                                  reduction_factor, is_alchemical, type_index,
                                  scale_factor);
        if (vdw.getUseParticleTypes()) {
            vdw.getParticleTypeParameters(type_index, sigma, epsilon);
        }
        nb_sigma[i] = sigma;
        nb_epsilon[i] = epsilon;
    }
}

auto Modify::ReferenceModifyKernel::buildAmberMatrix() -> void {
    if (nb_i.size() != nb_j.size()) {
        throw OpenMM::OpenMMException(
            "ModifyForce: nonbonded pair lists differ in length");
    }

    const std::size_t num_pairs = nb_i.size();
    const std::size_t num_particles = nb_charge.size();
    qq.resize(num_pairs);
    lj1.resize(num_pairs);
    lj2.resize(num_pairs);
    lj3.resize(num_pairs);
    lj4.resize(num_pairs);

    for (std::size_t k = 0; k < num_pairs; ++k) {
        const int i = nb_i[k];
        const int j = nb_j[k];
        if (i < 0 || j < 0 || static_cast<std::size_t>(i) >= num_particles ||
            static_cast<std::size_t>(j) >= num_particles) {
            throw OpenMM::OpenMMException(
                "ModifyForce: nonbonded pair index is out of range");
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
