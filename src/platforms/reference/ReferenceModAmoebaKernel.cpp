#include "ReferenceModAmoebaKernel.h"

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
        amoeba::FindForce<OpenMM::AmoebaMultipoleForce>(system));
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
