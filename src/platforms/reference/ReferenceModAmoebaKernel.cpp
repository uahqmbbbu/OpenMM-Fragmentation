#include "ReferenceModAmoebaKernel.h"
#include "nonbonded/buffered_vdw.h"

#include <algorithm>
#include <iostream>

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/Context.h>
#include <openmm/OpenMMException.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

auto Modify::ReferenceModAmoebaKernel::initialize(const OpenMM::System &system,
                                                  const ModAmoeba &force)
    -> void {
    mod_amoeba = &force;
    solute_to_full = force.getSoluteToFull();
    const auto &solute_system = force.getSoluteSystem();

    N = solute_system.getNumParticles();
    if (static_cast<int>(solute_to_full.size()) != N) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: solute mapping does not match solute System");
    }
    for (const int full_index : solute_to_full) {
        if (full_index < 0 || full_index >= system.getNumParticles()) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: solute-to-full index is out of range");
        }
    }

    // getInducedDipoles() 是非 const 接口，但只读取 Context 中的结果
    full_multipole = const_cast<OpenMM::AmoebaMultipoleForce *>(
        findForce<OpenMM::AmoebaMultipoleForce>(system));
    if (full_multipole == nullptr) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: no AmoebaMultipoleForce found in full System");
    }
    if (full_multipole->getPolarizationType() !=
        OpenMM::AmoebaMultipoleForce::Mutual) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: full System must use mutual polarization");
    }

    const double cutoff = force.getCutoff();
    const double vdw_cutoff = force.getVdwCutoff();
    if (cutoff <= 0.0 || vdw_cutoff <= 0.0) {
        throw OpenMM::OpenMMException("ModAmoeba: cutoff must be positive");
    }
    if (cutoff < 0.8 || vdw_cutoff < 0.8) {
        std::cerr << "ModAmoeba: warning: cutoff below 0.8 nm may be too small "
                  << "(Coulomb: " << cutoff << " nm, vdW: " << vdw_cutoff
                  << " nm)" << std::endl;
    }
    vdw_cutoff_sq = vdw_cutoff * vdw_cutoff;

    solute_positions.resize(N);
    solute_induced_dipoles.resize(N);
    lab_multipoles.resize(N);
    vdw_positions.resize(N);
    torques.resize(N);
    forces.resize(N);

    extractParameters(solute_system);
}

auto Modify::ReferenceModAmoebaKernel::execute(OpenMM::ContextImpl &context,
                                               bool includeForces,
                                               bool includeEnergy, int)
    -> double {
    auto *full_context = mod_amoeba->getFullContext();
    if (full_context == nullptr) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: full Context has not been bound");
    }
    full_multipole->getInducedDipoles(*full_context, full_induced_dipoles);

    const auto &data =
        *reinterpret_cast<OpenMM::ReferencePlatform::PlatformData *>(
            context.getPlatformData());
    const auto &full_positions = *data.positions;
    auto &full_forces = *data.forces;

    for (int i = 0; i < N; ++i) {
        solute_positions[i] = full_positions[solute_to_full[i]];
        solute_induced_dipoles[i] = full_induced_dipoles[solute_to_full[i]];
    }

    computeInteractions();

    if (includeForces) {
#pragma omp parallel for
        for (int i = 0; i < N; ++i) {
            full_forces[solute_to_full[i]] += forces[i];
        }
    }
    return includeEnergy ? energy : 0.0;
}

auto Modify::ReferenceModAmoebaKernel::updateSites() -> void {
    for (int i = 0; i < N; ++i) {
        const auto &site = multipole_sites[i];
        auto &lab = lab_multipoles[i];
        lab.position = solute_positions[i];
        lab.multipole = rotateToLabFrame(site, i, solute_positions);
        lab.induced_dipole = solute_induced_dipoles[i];
        lab.thole = site.thole;
        lab.damping_factor = site.damping_factor;

        const auto &vdw = vdw_sites[i];
        if (vdw.reduction == 0.0) {
            vdw_positions[i] = solute_positions[i];
        } else {
            const auto &parent = solute_positions[vdw.parent];
            vdw_positions[i] =
                parent + vdw.reduction * (solute_positions[i] - parent);
        }
    }
}

// vdW 力作用在缩减位点上，按杠杆关系分给原子本身和 parent
auto Modify::ReferenceModAmoebaKernel::addVdwForce(int particle,
                                                   const OpenMM::Vec3 &force)
    -> void {
    const auto &vdw = vdw_sites[particle];
    if (vdw.parent == particle) {
        forces[particle] += force;
    } else {
        forces[particle] += vdw.reduction * force;
        forces[vdw.parent] += (1.0 - vdw.reduction) * force;
    }
}

auto Modify::ReferenceModAmoebaKernel::computeInteractions() -> void {
    updateSites();
    energy = 0.0;
    std::fill(forces.begin(), forces.end(), OpenMM::Vec3());
    std::fill(torques.begin(), torques.end(), OpenMM::Vec3());

    for (const auto &pair : pairs) {
        const int i = pair.i;
        const int j = pair.j;

        const auto multipole =
            computeMultipolePair(lab_multipoles[i], lab_multipoles[j]);
        energy += multipole.energy;
        forces[i] += multipole.force_i;
        forces[j] += multipole.force_j;
        torques[i] += multipole.torque_i;
        torques[j] += multipole.torque_j;

        const auto r_ij = vdw_positions[i] - vdw_positions[j];
        const auto vdw = nonbonded::ComputeBuffered147(
            {r_ij[0], r_ij[1], r_ij[2]}, pair.epsilon, pair.sigma,
            vdw_cutoff_sq);
        energy += vdw.energy;
        addVdwForce(i, {vdw.force_i[0], vdw.force_i[1], vdw.force_i[2]});
        addVdwForce(j, {vdw.force_j[0], vdw.force_j[1], vdw.force_j[2]});
    }

    for (int i = 0; i < N; ++i) {
        mapTorqueToForces(multipole_sites[i], i, solute_positions, torques[i],
                          forces);
    }
}
