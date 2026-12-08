#include <exception>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "element.h"
#include "inp.h"
#include "main-mm-cli.h"
#include "md/md.h"
#include "system-prepare.h"

namespace {

auto BuildRunOptions(const MmCliOptions &opt, const InpOptions &inp,
                     const OpenMM::System &system) -> md::RunOptions {
    md::RunOptions run;
    run.steps = inp.GetInt("steps", 0);
    run.interval = inp.GetInt("interval", 1);
    run.minimize = inp.GetInt("minimize", 0) != 0;
    run.minimize_tolerance = inp.GetDouble("minimize_tol", 10.0);
    run.minimize_max_iterations = inp.GetInt("minimize_steps", 0);
    run.traj = opt.traj_file;
    run.format = md::FormatFromTraj(opt.traj_file);
    run.pbc = system.usesPeriodicBoundaryConditions();
    run.restart = opt.restart_file;
    return run;
}

auto Run(const MmCliOptions &opt) -> int {
    const auto inp = ParseInpFile(opt.input_file);

    OpenMM::Platform::loadPluginsFromDirectory(
        OpenMM::Platform::getDefaultPluginsDirectory());
#ifdef OPENMM_HAS_AMOEBA
    registerAmoebaSerializationProxies();
#endif

    PreparedContext full;
    full.system = LoadXml<OpenMM::System>(opt.system_file);
    full.integrator = LoadXml<OpenMM::Integrator>(opt.integrator_file);
    auto full_state = LoadXml<OpenMM::State>(opt.state_file);
    if (static_cast<int>(full_state->getPositions().size()) !=
        full.system->getNumParticles()) {
        throw std::runtime_error(
            "State and System have different particle counts");
    }

    std::vector<int> atomic_numbers(full.system->getNumParticles());
    for (int atom = 0; atom < full.system->getNumParticles(); ++atom) {
        atomic_numbers[atom] =
            AtomicNumberFromMass(full.system->getParticleMass(atom), atom);
    }

    auto &platform =
        SetupPlatform(opt.platform_name, opt.threads, opt.cuda_device);
    full.context = std::make_unique<OpenMM::Context>(
        *full.system, *full.integrator, platform);
    ApplyFullState(*full.context, *full_state);
    PrintPreparedSystem("Full", full);

    const auto run = BuildRunOptions(opt, inp, *full.system);
    if (opt.sp) {
        md::SinglePoint(*full.context, run, atomic_numbers);
    } else {
        md::Dynamics(full.integrator.get(), *full.context, run, atomic_numbers);
    }
    return 0;
}

} // namespace

auto main(int argc, char *argv[]) -> int {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    const auto opt = ParseMMCLI(argc, argv);
    try {
        return Run(opt);
    } catch (const std::exception &error) {
        std::cerr << "ERROR: " << error.what() << std::endl;
        return 1;
    }
}
