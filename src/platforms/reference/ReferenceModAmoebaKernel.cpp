#include "ReferenceModAmoebaKernel.h"
#include "ReferenceSoluteContext.h"
#include "platforms/common/ModAmoebaSetup.h"

#include <utility>

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/Context.h>
#include <openmm/State.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

auto Modify::ReferenceModAmoebaKernel::initialize(const OpenMM::System &system,
                                                  const ModAmoeba &force)
    -> void {
    auto setup = amoeba::LoadSetup(system, force);
    N = setup.N;
    solute_to_full = std::move(setup.solute_to_full);
    solute_context = setup.solute_context;
    solute_multipole = setup.solute_multipole;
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
    // 溶质扣除：-E_sol、-F_sol，溶质 Context 自己做 SCF
    UpdateSoluteContext(context, solute_to_full, solute_positions,
                        *solute_context);
    const OpenMM::State solute_state =
        solute_context->getState(OpenMM::State::Energy | OpenMM::State::Forces);
    const double solute_energy = solute_state.getPotentialEnergy();
    const auto &solute_forces = solute_state.getForces();

    // 片段间修正：E_LR、F_LR，诱导偶极固定为溶质 SCF 的 mu_sol
    energy = 0.0;
    if (!pairs.empty()) {
        solute_multipole->getInducedDipoles(*solute_context,
                                            solute_induced_dipoles);
        computeInteractions();
    }

    if (includeForces) {
        const auto &data =
            *reinterpret_cast<OpenMM::ReferencePlatform::PlatformData *>(
                context.getPlatformData());
        auto &full_forces = *data.forces;
        // 没有原子对时 forces 保持初始化时的零
#pragma omp parallel for
        for (int i = 0; i < N; ++i) {
            full_forces[solute_to_full[i]] += forces[i] - solute_forces[i];
        }
    }
    return includeEnergy ? energy - solute_energy : 0.0;
}
