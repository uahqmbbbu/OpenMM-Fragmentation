#include "ReferenceModAmoebaKernel.h"
#include "nonbonded/buffered_vdw.h"
#include "unit.h"

#include <iostream>

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/Context.h>
#include <openmm/OpenMMException.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

auto Modify::ReferenceModAmoebaKernel::initialize(const OpenMM::System &system,
                                                  const ModAmoeba &force)
    -> void {
    owner = &force;
    solute_to_full = force.getSoluteToFull();
    solute_system = &force.getSoluteSystem();

    N = static_cast<int>(solute_system->getNumParticles());
    if (static_cast<int>(solute_to_full.size()) != N) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: solute mapping does not match solute System");
    }
    nb_i = force.getNonbondedI();
    nb_j = force.getNonbondedJ();
    solute_positions.resize(N);
    solute_dipoles.resize(N);
    torques.resize(N);

    for (int i = 0; i < system.getNumForces(); ++i) {
        if (full_multipole == nullptr) {
            full_multipole = dynamic_cast<const OpenMM::AmoebaMultipoleForce *>(
                &system.getForce(i));
        }
    }
    if (full_multipole == nullptr) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: no AmoebaMultipoleForce found in full System");
    }
    if (full_multipole->getPolarizationType() !=
        OpenMM::AmoebaMultipoleForce::Mutual) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: full System must use mutual polarization");
    }

    cut_coul = force.getCutCoul();
    cut_vdwl = force.getCutVdwl();
    if (cut_coul <= 0.0 || cut_vdwl <= 0.0) {
        throw OpenMM::OpenMMException("ModAmoeba: cutoff must be positive");
    }
    if (cut_coul < 0.8 || cut_vdwl < 0.8) {
        std::cerr << "ModAmoeba: warning: cutoff below 0.8 nm may be too small "
                  << "(Coulomb: " << cut_coul << " nm, vdW: " << cut_vdwl
                  << " nm)" << std::endl;
    }
    cutsq_vdwl = cut_vdwl * cut_vdwl;

    extractNonbondedParameters(*solute_system);
}

auto Modify::ReferenceModAmoebaKernel::execute(OpenMM::ContextImpl &context,
                                               bool includeForces,
                                               bool includeEnergy, int)
    -> double {
    auto *full_context = owner->getFullContext();
    if (full_context == nullptr) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: full Context has not been bound");
    }
    const_cast<OpenMM::AmoebaMultipoleForce *>(full_multipole)
        ->getInducedDipoles(*full_context, full_dipoles);

    const auto &data =
        *reinterpret_cast<OpenMM::ReferencePlatform::PlatformData *>(
            context.getPlatformData());
    auto *pos_ptr = data.positions->data();
    auto &forces = *data.forces;

    for (int i = 0; i < N; ++i) {
        const int full_index = solute_to_full[i];
        if (full_index < 0 ||
            full_index >= context.getSystem().getNumParticles()) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: solute-to-full index is out of range");
        }
        solute_positions[i] = pos_ptr[full_index];
        solute_dipoles[i] = full_dipoles[full_index];
    }

    energy_nb = 0.0;
    forces_nb.assign(N, OpenMM::Vec3(0.0, 0.0, 0.0));
    computeAmoebaNonbonded(solute_positions);

    if (includeForces) {
#pragma omp parallel for
        for (int i = 0; i < N; ++i) {
            forces[solute_to_full[i]] += forces_nb[i];
        }
    }
    return includeEnergy ? energy_nb : 0.0;
}

auto Modify::ReferenceModAmoebaKernel::computeAmoebaNonbonded(
    const std::vector<OpenMM::Vec3> &positions) -> void {
    constexpr double coupling = unit::INV_4PI_EPSILON0;
    for (int i = 0; i < N; ++i) {
        const auto multipole = toLabFrame(frames[i], i, positions);
        lab_multipoles[i].position = positions[i];
        lab_multipoles[i].charge = multipole.charge;
        lab_multipoles[i].dipole = multipole.dipole;
        lab_multipoles[i].quadrupole = multipole.quadrupole;
        lab_multipoles[i].thole = nb_thole[i];
        lab_multipoles[i].damping_factor = nb_damping[i];

        if (vdw_reduction[i] == 0.0) {
            vdw_positions[i] = positions[i];
        } else {
            vdw_positions[i] =
                positions[vdw_parent[i]] +
                vdw_reduction[i] * (positions[i] - positions[vdw_parent[i]]);
        }
    }
    std::fill(torques.begin(), torques.end(), OpenMM::Vec3(0.0, 0.0, 0.0));

    for (std::size_t k = 0; k < nb_i.size(); ++k) {
        const int i = nb_i[k];
        const int j = nb_j[k];
        const auto multipole = computeMultipolePair(
            lab_multipoles[i], lab_multipoles[j], solute_dipoles[i],
            solute_dipoles[j], coupling);
        energy_nb += multipole.energy;
        forces_nb[i] += multipole.force_i;
        forces_nb[j] += multipole.force_j;
        torques[i] += multipole.torque_i;
        torques[j] += multipole.torque_j;

        const nonbonded::Vec3 r_ij{vdw_positions[i][0] - vdw_positions[j][0],
                                   vdw_positions[i][1] - vdw_positions[j][1],
                                   vdw_positions[i][2] - vdw_positions[j][2]};
        const auto vdw = nonbonded::ComputeBuffered147(
            r_ij, pair_epsilon[k], pair_sigma[k], cutsq_vdwl);
        energy_nb += vdw.energy;
        const OpenMM::Vec3 force_i{vdw.force_i[0], vdw.force_i[1],
                                   vdw.force_i[2]};
        const OpenMM::Vec3 force_j{vdw.force_j[0], vdw.force_j[1],
                                   vdw.force_j[2]};
        if (vdw_parent[i] == i) {
            forces_nb[i] += force_i;
        } else {
            forces_nb[i] += vdw_reduction[i] * force_i;
            forces_nb[vdw_parent[i]] += (1.0 - vdw_reduction[i]) * force_i;
        }
        if (vdw_parent[j] == j) {
            forces_nb[j] += force_j;
        } else {
            forces_nb[j] += vdw_reduction[j] * force_j;
            forces_nb[vdw_parent[j]] += (1.0 - vdw_reduction[j]) * force_j;
        }
    }

    for (int i = 0; i < N; ++i) {
        addTorqueToForces(frames[i], i, positions, torques[i], forces_nb);
    }
}
