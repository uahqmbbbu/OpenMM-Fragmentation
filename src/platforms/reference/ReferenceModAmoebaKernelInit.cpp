#include "ReferenceModAmoebaKernel.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/OpenMMException.h>

#include <utility>

namespace {
template <typename... Args>
auto get_vdw_particle_parameters(const OpenMM::AmoebaVdwForce &vdw, int,
                                 Args &...args)
    -> decltype(vdw.getParticleParameters(args..., std::declval<double &>()),
                void()) {
    double scale_factor;
    vdw.getParticleParameters(args..., scale_factor);
}

template <typename... Args>
void get_vdw_particle_parameters(const OpenMM::AmoebaVdwForce &vdw, long,
                                 Args &...args) {
    vdw.getParticleParameters(args...);
}
} // namespace

auto Modify::ReferenceModAmoebaKernel::extractNonbondedParameters(
    const OpenMM::System &system) -> void {
    for (int i = 0; i < system.getNumForces(); ++i) {
        const auto &force = system.getForce(i);
        if (amoeba_multipole == nullptr) {
            amoeba_multipole =
                dynamic_cast<const OpenMM::AmoebaMultipoleForce *>(&force);
        }
        if (amoeba_vdw == nullptr) {
            amoeba_vdw = dynamic_cast<const OpenMM::AmoebaVdwForce *>(&force);
        }
    }
    if (amoeba_multipole == nullptr || amoeba_vdw == nullptr) {
        throw OpenMM::OpenMMException("ModAmoeba: Multipole and Vdw forces are "
                                      "required in solute System");
    }

    nb_charge.assign(N, 0.0);
    nb_dipole.assign(N, std::vector<double>(3, 0.0));
    nb_quadrupole.assign(N, std::vector<double>(9, 0.0));
    nb_sigma.assign(N, 0.0);
    nb_epsilon.assign(N, 0.0);
    extractAmoebaParameters(*amoeba_multipole, *amoeba_vdw);
}

auto Modify::ReferenceModAmoebaKernel::extractAmoebaParameters(
    const OpenMM::AmoebaMultipoleForce &multipole,
    const OpenMM::AmoebaVdwForce &vdw) -> void {

    for (int i = 0; i < multipole.getNumMultipoles(); ++i) {
        int axis_type, atom_z, atom_x, atom_y;
        double thole, damping_factor, polarity;
        multipole.getMultipoleParameters(
            i, nb_charge[i], nb_dipole[i], nb_quadrupole[i], axis_type, atom_z,
            atom_x, atom_y, thole, damping_factor, polarity);

        int parent_index, type_index;
        double sigma, epsilon, reduction_factor;
        bool is_alchemical;
        get_vdw_particle_parameters(vdw, 0, i, parent_index, sigma, epsilon,
                                    reduction_factor, is_alchemical,
                                    type_index);
        if (vdw.getUseParticleTypes()) {
            vdw.getParticleTypeParameters(type_index, sigma, epsilon);
        }
        nb_sigma[i] = sigma;
        nb_epsilon[i] = epsilon;
    }
}
