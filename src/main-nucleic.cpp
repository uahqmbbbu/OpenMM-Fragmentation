#include <exception>
#include <iostream>
#include <memory>
#include <vector>

#include "ModifyForce.h"

#include "cli-main.h"
#include "element.h"
#include "fragment/nucleic.h"
#include "fragment/serialize.h"
#include "inp.h"
#include "ipc/shm_channel.h"
#include "md/md.h"
#include "system-prepare.h"

extern "C" void registerReferenceModifyKernelFactories();

auto main(int argc, char *argv[]) -> int {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    const auto opt = ParseCLI(argc, argv);
    const auto inp = ParseInpFile(opt.input_file);
    auto prepared = PrepareSystems(opt, inp);

    auto nucleic = std::move(prepared.solute);
    auto full = std::move(prepared.full);
    auto full_state = std::move(prepared.full_state);
    auto nuc2full = std::move(prepared.solute_to_full);
    auto nuc_regions = std::move(prepared.solute_regions);

    auto &solute_platform = SetupPlatform(opt.platform_names[1], opt.threads[1],
                                          opt.cuda_device[1]);
    nucleic.context = std::make_unique<OpenMM::Context>(
        *nucleic.system, *nucleic.integrator, solute_platform);
    ApplySoluteState(*nucleic.context, *full_state, nuc2full);

    PrintPreparedSystem("Nucleic", nucleic);
    std::cout << "Mapped solute atoms: " << nuc2full.size() << std::endl;

    NucleicFragment fragment(*nucleic.system, nuc_regions);
    fragment.Initialize();

    std::vector<int> atomic_numbers(nucleic.system->getNumParticles());
    for (int atom = 0; atom < nucleic.system->getNumParticles(); ++atom) {
        atomic_numbers[atom] =
            AtomicNumberFromMass(nucleic.system->getParticleMass(atom), atom);
    }
    const auto frags_blob = frag_ser::Serialize(fragment.frags);

    const std::string shm_name = inp.GetOne("shm", "mlp0");
    auto channel = MLPipc::server::Create(
        shm_name, static_cast<MLPipc::u32>(nucleic.system->getNumParticles()),
        frags_blob, atomic_numbers);

    registerReferenceModifyKernelFactories();

    const double cut_coul = inp.GetDouble("cutoff", 0.8);
    const double cut_vdwl = inp.GetDouble("vdwcutoff", cut_coul);
    auto *modify_force = new Modify::ModifyForce(
        std::move(nucleic.context), std::move(channel), cut_coul, cut_vdwl,
        std::move(nuc2full), std::move(fragment.nb_i),
        std::move(fragment.nb_j));

    full.system->addForce(modify_force);
    auto &full_platform = SetupPlatform(opt.platform_names[0], opt.threads[0],
                                        opt.cuda_device[0]);
    full.context = std::make_unique<OpenMM::Context>(
        *full.system, *full.integrator, full_platform);
    ApplyFullState(*full.context, *full_state);
    PrintPreparedSystem("Full", full);

    std::vector<int> full_atomic_numbers(full.system->getNumParticles());
    for (int atom = 0; atom < full.system->getNumParticles(); ++atom) {
        full_atomic_numbers[atom] =
            AtomicNumberFromMass(full.system->getParticleMass(atom), atom);
    }

    md::RunOptions run;
    run.steps = inp.GetInt("steps", 0);
    run.interval = inp.GetInt("interval", 1);
    run.minimize = inp.GetInt("minimize", 0) != 0;
    run.minimize_tolerance = inp.GetDouble("minimize_tol", 10.0);
    run.minimize_max_iterations = inp.GetInt("minimize_steps", 0);
    run.traj = opt.traj_file;
    run.format = md::FormatFromTraj(opt.traj_file);
    run.pbc = full.system->usesPeriodicBoundaryConditions();
    run.restart = opt.restart_file;

    if (opt.sp) {
        md::SinglePoint(*full.context, run, full_atomic_numbers);
    } else {
        md::Dynamics(full.integrator.get(), *full.context, run,
                     full_atomic_numbers);
    }
    return 0;
}
