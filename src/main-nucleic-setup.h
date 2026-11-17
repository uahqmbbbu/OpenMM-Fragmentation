#pragma once

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ModAmoeba.h"
#include "ModMLP.h"
#include "ModMM.h"
#include "ModNonbonded.h"

#include "element.h"
#include "fragment/nucleic.h"
#include "fragment/serialize.h"
#include "inp.h"
#include "ipc/shm_channel.h"
#include "main-nucleic-cli.h"
#include "md/md.h"
#include "system-prepare.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/NonbondedForce.h>

namespace main_setup {

inline auto CreateSoluteContext(PreparedContext &solute, const CliOptions &opt,
                                const OpenMM::State &full_state,
                                const std::vector<int> &solute_to_full)
    -> std::shared_ptr<OpenMM::Context> {
    auto &platform = SetupPlatform(opt.platform_names[1], opt.threads[1],
                                   opt.cuda_device[1]);
    solute.context = std::make_unique<OpenMM::Context>(
        *solute.system, *solute.integrator, platform);
    ApplySoluteState(*solute.context, full_state, solute_to_full);
    PrintPreparedSystem("Nucleic", solute);
    std::cout << "Mapped solute atoms: " << solute_to_full.size() << std::endl;
    return {std::move(solute.context)};
}

inline auto GetAtomicNumbers(const OpenMM::System &system) -> std::vector<int> {
    std::vector<int> atomic_numbers(system.getNumParticles());
    for (int atom = 0; atom < system.getNumParticles(); ++atom) {
        atomic_numbers[atom] =
            AtomicNumberFromMass(system.getParticleMass(atom), atom);
    }
    return atomic_numbers;
}

inline auto CreateMLPChannel(const OpenMM::System &solute_system,
                             const InpOptions &inp,
                             const NucleicFragment &fragment,
                             const std::vector<int> &atomic_numbers)
    -> std::unique_ptr<MLPipc::Channel> {
    const auto frags_blob = frag_ser::Serialize(fragment.frags);
    const std::string shm_name = inp.GetOne("shm", "mlp0");
    return MLPipc::server::Create(
        shm_name, static_cast<MLPipc::u32>(solute_system.getNumParticles()),
        frags_blob, atomic_numbers);
}

inline void AddModMM(OpenMM::System &full_system,
                     const std::shared_ptr<OpenMM::Context> &solute_context,
                     const std::vector<int> &solute_to_full) {
    auto *mod_mm = new Modify::ModMM();
    mod_mm->setSoluteToFull(solute_to_full);
    mod_mm->setSoluteContext(solute_context);
    full_system.addForce(mod_mm);
}

inline void AddLongRangeForce(OpenMM::System &full_system,
                              std::unique_ptr<OpenMM::System> long_range_system,
                              const InpOptions &inp,
                              const std::vector<int> &solute_to_full,
                              const NucleicFragment &fragment) {
    bool has_nonbonded = false;
    bool has_amoeba_multipole = false;
    bool has_amoeba_vdw = false;
    for (int i = 0; i < long_range_system->getNumForces(); ++i) {
        const auto &force = long_range_system->getForce(i);
        has_nonbonded = has_nonbonded ||
                        dynamic_cast<const OpenMM::NonbondedForce *>(&force);
        has_amoeba_multipole =
            has_amoeba_multipole ||
            dynamic_cast<const OpenMM::AmoebaMultipoleForce *>(&force);
        has_amoeba_vdw = has_amoeba_vdw ||
                         dynamic_cast<const OpenMM::AmoebaVdwForce *>(&force);
    }

    auto configure = [&](auto &force) {
        force.setSoluteToFull(solute_to_full);
        force.setNonbondedI(fragment.nb_i);
        force.setNonbondedJ(fragment.nb_j);
        force.setSoluteSystem(std::move(long_range_system));
    };
    const double cut_coul = inp.GetDouble("cutoff", 0.8);
    if (has_amoeba_multipole && has_amoeba_vdw) {
        const double cut_vdwl = inp.GetDouble("vdwcutoff", cut_coul);
        auto *mod_amoeba = new Modify::ModAmoeba();
        configure(*mod_amoeba);
        mod_amoeba->setCutCoul(cut_coul);
        mod_amoeba->setCutVdwl(cut_vdwl);
        full_system.addForce(mod_amoeba);
    } else if (has_nonbonded) {
        auto *mod_nonbonded = new Modify::ModNonbonded();
        configure(*mod_nonbonded);
        mod_nonbonded->setCutoff(cut_coul);
        full_system.addForce(mod_nonbonded);
    } else {
        throw std::runtime_error(
            "ERROR: --solute-system has no supported nonbonded forces");
    }
}

inline void AddModMLP(OpenMM::System &full_system,
                      std::unique_ptr<MLPipc::Channel> channel,
                      const std::vector<int> &solute_to_full) {
    auto *mod_mlp = new Modify::ModMLP();
    mod_mlp->setSoluteToFull(solute_to_full);
    mod_mlp->setChannel(std::move(channel));
    full_system.addForce(mod_mlp);
}

inline void BindAmoebaFullContext(OpenMM::System &full_system,
                                  OpenMM::Context &full_context) {
    for (int i = 0; i < full_system.getNumForces(); ++i) {
        auto *mod_amoeba =
            dynamic_cast<Modify::ModAmoeba *>(&full_system.getForce(i));
        if (mod_amoeba != nullptr) {
            mod_amoeba->setFullContext(&full_context);
        }
    }
}

inline void CreateFullContext(PreparedContext &full, const CliOptions &opt,
                              const OpenMM::State &full_state) {
    auto &platform = SetupPlatform(opt.platform_names[0], opt.threads[0],
                                   opt.cuda_device[0]);
    full.context = std::make_unique<OpenMM::Context>(
        *full.system, *full.integrator, platform);
    ApplyFullState(*full.context, full_state);
    PrintPreparedSystem("Full", full);
}

inline auto BuildRunOptions(const CliOptions &opt, const InpOptions &inp,
                            const OpenMM::System &full_system)
    -> md::RunOptions {
    md::RunOptions run;
    run.steps = inp.GetInt("steps", 0);
    run.interval = inp.GetInt("interval", 1);
    run.minimize = inp.GetInt("minimize", 0) != 0;
    run.minimize_tolerance = inp.GetDouble("minimize_tol", 10.0);
    run.minimize_max_iterations = inp.GetInt("minimize_steps", 0);
    run.traj = opt.traj_file;
    run.format = md::FormatFromTraj(opt.traj_file);
    run.pbc = full_system.usesPeriodicBoundaryConditions();
    run.restart = opt.restart_file;
    return run;
}

} // namespace main_setup
