#include <iostream>
#include <utility>

#include "fragment/nucleic.h"
#include "inp.h"
#include "main-cli.h"
#include "main-nucleic-setup.h"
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

    auto solute_context = main_setup::CreateSoluteContext(
        nucleic, opt, *full_state, prepared.solute_to_full);

    const auto nucleic_atomic_numbers =
        main_setup::GetAtomicNumbers(*nucleic.system);
    const auto full_atomic_numbers = main_setup::GetAtomicNumbers(*full.system);

    NucleicFragment fragment(*nucleic.system, prepared.solute_regions);
    fragment.Initialize();

    auto channel = main_setup::CreateMLPChannel(*nucleic.system, inp, fragment,
                                                nucleic_atomic_numbers);

    registerReferenceModifyKernelFactories();
    auto long_range_system = LoadXml<OpenMM::System>(opt.solute_system);
    main_setup::AddModMM(*full.system, solute_context, prepared.solute_to_full);

    main_setup::AddLongRangeForce(*full.system, std::move(long_range_system),
                                  inp, prepared.solute_to_full, fragment);
    main_setup::AddModMLP(*full.system, std::move(channel),
                          prepared.solute_to_full);

    main_setup::CreateFullContext(full, opt, *full_state);
    const auto run = main_setup::BuildRunOptions(opt, inp, *full.system);
    if (opt.sp) {
        md::SinglePoint(*full.context, run, full_atomic_numbers);
    } else {
        md::Dynamics(full.integrator.get(), *full.context, run,
                     full_atomic_numbers);
    }
    return 0;
}
