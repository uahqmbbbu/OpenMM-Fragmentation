#include <iostream>
#include <utility>
#include <vector>

#include "fragment/nucleic.h"
#include "inp.h"
#include "main-nucleic-cli.h"
#include "main-nucleic-setup.h"
#include "md/md.h"
#include "system-prepare.h"

extern "C" void registerReferenceModifyKernelFactories();
#ifdef OPENMM_HAS_CUDA
#include "platforms/cuda/CudaModifyLoader.h"
#endif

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

    auto solute_context = main_setup::CreateSoluteContext(
        nucleic, opt, *full_state, prepared.solute_to_full);

    const auto nucleic_atomic_numbers =
        main_setup::GetAtomicNumbers(*nucleic.system);
    const auto full_atomic_numbers = main_setup::GetAtomicNumbers(*full.system);

    NucleicFragment fragment(*nucleic.system, prepared.solute_regions);
    fragment.Initialize();

    registerReferenceModifyKernelFactories();
#ifdef OPENMM_HAS_CUDA
    if (opt.platform_names[0] == "CUDA") { RegisterCudaModifyKernels(); }
#endif
    main_setup::AddModMM(*full.system, solute_context, prepared.solute_to_full);

    if (!opt.no_long_range) {
        auto long_range_system = LoadXml<OpenMM::System>(opt.solute_system);
        main_setup::AddLongRangeForce(*full.system,
                                      std::move(long_range_system),
                                      prepared.solute_to_full, fragment);
    }
    if (!opt.no_mlp) {
        main_setup::AddModMLP(
            *full.system,
            main_setup::CreateMLPChannel(*nucleic.system, inp, fragment,
                                         nucleic_atomic_numbers),
            prepared.solute_to_full);
    }

    // 多帧单点按 force group 拆分能量；group 须在建 Context 前设好
    std::vector<main_setup::EnergyGroup> energy_groups;
    if (!opt.frames_file.empty()) {
        energy_groups = main_setup::AssignEnergyGroups(*full.system);
    }

    main_setup::CreateFullContext(full, opt, *full_state);
    const auto run = main_setup::BuildRunOptions(opt, inp, *full.system);
    if (!opt.frames_file.empty()) {
        main_setup::SinglePointFrames(*full.context, energy_groups,
                                      opt.frames_file, opt.state_file,
                                      opt.energies_file);
    } else if (opt.sp) {
        md::SinglePoint(*full.context, run, full_atomic_numbers);
    } else {
        md::Dynamics(full.integrator.get(), *full.context, run,
                     full_atomic_numbers);
    }
    return 0;
}
