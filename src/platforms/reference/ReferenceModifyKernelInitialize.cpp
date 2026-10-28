#include "ReferenceModifyKernel.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/NonbondedForce.h>
#include <openmm/OpenMMException.h>

namespace {

struct NonbondedForces {
    const OpenMM::NonbondedForce *amber{nullptr};
    const OpenMM::AmoebaMultipoleForce *multipole{nullptr};
    const OpenMM::AmoebaVdwForce *vdw{nullptr};
};

auto FindNonbondedForces(const OpenMM::System &system) -> NonbondedForces {
    NonbondedForces forces;
    for (int i = 0; i < system.getNumForces(); ++i) {
        const auto &force = system.getForce(i);
        if (forces.amber == nullptr) {
            forces.amber = dynamic_cast<const OpenMM::NonbondedForce *>(&force);
        }
        if (forces.multipole == nullptr) {
            forces.multipole =
                dynamic_cast<const OpenMM::AmoebaMultipoleForce *>(&force);
        }
        if (forces.vdw == nullptr) {
            forces.vdw = dynamic_cast<const OpenMM::AmoebaVdwForce *>(&force);
        }
    }
    return forces;
}

} // namespace

auto Modify::ReferenceModifyKernel::extractAmberParameters(
    const OpenMM::NonbondedForce &nonbonded) -> void {
    if (nonbonded.getNumParticles() != static_cast<int>(nb_charge.size())) {
        throw OpenMM::OpenMMException(
            "ModifyForce: NonbondedForce particle count mismatch");
    }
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

auto Modify::ReferenceModifyKernel::extractNonbondedParameters(
    const OpenMM::System &system) -> void {
    const auto forces = FindNonbondedForces(system);
    use_amoeba = forces.multipole != nullptr || forces.vdw != nullptr;
    amoeba_multipole =
        const_cast<OpenMM::AmoebaMultipoleForce *>(forces.multipole);
    if (use_amoeba && (forces.multipole == nullptr || forces.vdw == nullptr)) {
        throw OpenMM::OpenMMException(
            "ModifyForce: AMOEBA requires AmoebaMultipoleForce and "
            "AmoebaVdwForce");
    }
    if (!use_amoeba && forces.amber == nullptr) {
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
        extractAmoebaParameters(*forces.multipole, *forces.vdw);
    } else {
        extractAmberParameters(*forces.amber);
    }
}
