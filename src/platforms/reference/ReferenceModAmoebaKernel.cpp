#include "ReferenceModAmoebaKernel.h"
#include "platforms/common/ModAmoebaSetup.h"

#include <utility>

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/Context.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

auto Modify::ReferenceModAmoebaKernel::initialize(const OpenMM::System &system,
                                                  const ModAmoeba &force)
    -> void {
    auto setup = amoeba::LoadSetup(system, force);
    N = setup.N;
    solute_to_full = std::move(setup.solute_to_full);
    full_multipole = setup.full_multipole;
    vdw_settings = setup.vdw;
    vdw_potential = amoeba::SelectVdwPotential(vdw_settings.potential);
    multipole_sites = std::move(setup.multipole_sites);
    vdw_sites = std::move(setup.vdw_sites);
    pairs = std::move(setup.pairs);

    solute_positions.resize(N);
    solute_induced_dipoles.resize(N);
    lab_multipoles.resize(N);
    vdw_positions.resize(N);
    torques.resize(N);
    forces.resize(N);
}

auto Modify::ReferenceModAmoebaKernel::execute(OpenMM::ContextImpl &context,
                                               bool includeForces,
                                               bool includeEnergy, int)
    -> double {
    // ModAmoeba 挂在 full System 上，所在 Context 即 full Context
    full_multipole->getInducedDipoles(context.getOwner(), full_induced_dipoles);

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
