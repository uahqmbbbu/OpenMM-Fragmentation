#include "ReferenceModLongRangeKernel.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/NonbondedForce.h>
#include <openmm/OpenMMException.h>

auto Modify::ReferenceModLongRangeKernel::extractNonbondedParameters(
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
            "ModLongRange: no supported nonbonded force found");
    }

    nb_charge.assign(N, 0.0);
    nb_dipole.assign(N, std::vector<double>(3, 0.0));
    nb_quadrupole.assign(N, std::vector<double>(9, 0.0));
    nb_sigma.assign(N, 0.0);
    nb_epsilon.assign(N, 0.0);

    if (use_amoeba) {
        extractAmoebaParameters(*amoeba_multipole, *amoeba_vdw);
    } else {
        extractAmberParameters(*amber_nonbonded);
    }
}

auto Modify::ReferenceModLongRangeKernel::extractAmoebaParameters(
    const OpenMM::AmoebaMultipoleForce &multipole,
    const OpenMM::AmoebaVdwForce &vdw) -> void {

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
