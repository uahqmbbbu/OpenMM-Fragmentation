#include "ReferenceModAmoebaKernel.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/OpenMMException.h>
#include <openmm/internal/AmoebaVdwForceImpl.h>

#include <algorithm>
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
        if (solute_multipole == nullptr) {
            solute_multipole =
                dynamic_cast<const OpenMM::AmoebaMultipoleForce *>(&force);
        }
        if (amoeba_vdw == nullptr) {
            amoeba_vdw = dynamic_cast<const OpenMM::AmoebaVdwForce *>(&force);
        }
    }
    if (solute_multipole == nullptr || amoeba_vdw == nullptr) {
        throw OpenMM::OpenMMException("ModAmoeba: Multipole and Vdw forces are "
                                      "required in solute System");
    }
    if (solute_multipole->getNumMultipoles() != N ||
        amoeba_vdw->getNumParticles() != N) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: AMOEBA particle counts do not match solute System");
    }
    if (amoeba_vdw->getPotentialFunction() !=
        OpenMM::AmoebaVdwForce::Buffered147) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: only buffered 14-7 vdW is supported");
    }

    frames.resize(N);
    lab_multipoles.resize(N);
    nb_thole.resize(N);
    nb_damping.resize(N);
    vdw_parent.resize(N);
    vdw_reduction.resize(N);
    vdw_positions.resize(N);

    std::vector<int> vdw_type;
    std::vector<std::vector<double>> sigma_matrix;
    std::vector<std::vector<double>> epsilon_matrix;

    OpenMM::AmoebaVdwForceImpl::createParameterMatrix(
        vdw, vdw_type, sigma_matrix, epsilon_matrix);

    for (int i = 0; i < N; ++i) {
        double polarity;
        std::vector<double> local_dipole;
        std::vector<double> local_quadrupole;
        multipole.getMultipoleParameters(
            i, frames[i].local.charge, local_dipole, local_quadrupole,
            frames[i].axis_type, frames[i].atom_z, frames[i].atom_x,
            frames[i].atom_y, nb_thole[i], nb_damping[i], polarity);
        std::copy(local_dipole.begin(), local_dipole.end(),
                  frames[i].local.dipole.begin());
        std::copy(local_quadrupole.begin(), local_quadrupole.end(),
                  frames[i].local.quadrupole.begin());

        double sigma, epsilon;
        bool is_alchemical;
        int type_index;
        get_vdw_particle_parameters(vdw, 0, i, vdw_parent[i], sigma, epsilon,
                                    vdw_reduction[i], is_alchemical,
                                    type_index);
        if (is_alchemical ||
            vdw.getAlchemicalMethod() != OpenMM::AmoebaVdwForce::None) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: alchemical vdW is not supported");
        }
        if (vdw_parent[i] < 0 || vdw_parent[i] >= N) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: vdW parent index is out of range");
        }
    }

    if (nb_i.size() != nb_j.size()) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: nonbonded pair lists differ in length");
    }
    pair_sigma.resize(nb_i.size());
    pair_epsilon.resize(nb_i.size());
    for (std::size_t k = 0; k < nb_i.size(); ++k) {
        const int i = nb_i[k];
        const int j = nb_j[k];
        if (i < 0 || j < 0 || i >= N || j >= N || i == j) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: invalid nonbonded pair index");
        }
        pair_sigma[k] = sigma_matrix[vdw_type[i]][vdw_type[j]];
        pair_epsilon[k] = epsilon_matrix[vdw_type[i]][vdw_type[j]];
    }
}
