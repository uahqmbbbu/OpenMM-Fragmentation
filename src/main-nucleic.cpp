#include <exception>
#include <iostream>

#include "cli-main.h"
#include "inp.h"
#include "system-prepare.h"

auto main(int argc, char *argv[]) -> int {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    const auto opt = ParseCLI(argc, argv);
    const auto inp = ParseInpFile(opt.input_file);
    auto prepared = PrepareSystems(opt, inp);

    PrintPreparedSystem("Full", prepared.full);
    PrintPreparedSystem("Nucleic", prepared.nucleic);
    std::cout << "Mapped nucleic atoms: " << prepared.nucleic_to_full.size()
              << '\n';

    const auto full_energy = prepared.full.context->getState(
        OpenMM::State::Positions | OpenMM::State::Energy);
    const auto nucleic_energy = prepared.nucleic.context->getState(
        OpenMM::State::Positions | OpenMM::State::Energy);
    std::cout << "Full MM potential energy: "
              << full_energy.getPotentialEnergy() << '\n';
    std::cout << "Nucleic MM potential energy: "
              << nucleic_energy.getPotentialEnergy() << '\n';
    return 0;
}
