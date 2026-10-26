#include <exception>
#include <iostream>

#include "cli-main.h"
#include "fragment/nucleic.h"
#include "inp.h"
#include "system-prepare.h"

auto main(int argc, char *argv[]) -> int {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    const auto opt = ParseCLI(argc, argv);
    const auto inp = ParseInpFile(opt.input_file);
    auto prepared = PrepareSystems(opt, inp);

    auto full = std::move(prepared.full);
    auto nucleic = std::move(prepared.solute);
    auto nuc2full = std::move(prepared.solute_to_full);
    auto nuc_regions = std::move(prepared.solute_regions);

    PrintPreparedSystem("Full", full);
    PrintPreparedSystem("Nucleic", nucleic);
    std::cout << "Mapped solute atoms: " << nuc2full.size() << std::endl;

    NucleicFragment fragment(*nucleic.system, nuc_regions);
    fragment.Initialize();

    int overlap_count = 0;
    int cap_count = 0;
    for (const auto &frag : fragment.frags) {
        if (frag.type == FragmentType::CHAIN_OVERLAP) { ++overlap_count; }
        for (const auto &cap : frag.addh) {
            cap_count += static_cast<int>(cap.con.size());
        }
    }
    std::cout << "Nucleic fragmentation: " << fragment.group2atom.size()
              << " nucleotides, "
              << fragment.frags.size() - static_cast<std::size_t>(overlap_count)
              << " main fragments, " << overlap_count << " overlap fragments, "
              << cap_count << " cap hydrogens\n";

    const auto full_energy = full.context->getState(OpenMM::State::Positions |
                                                    OpenMM::State::Energy);
    const auto solute_energy = nucleic.context->getState(
        OpenMM::State::Positions | OpenMM::State::Energy);
    std::cout << "Full MM potential energy: "
              << full_energy.getPotentialEnergy() << std::endl;
    std::cout << "Solute MM potential energy: "
              << solute_energy.getPotentialEnergy() << std::endl;
    return 0;
}
