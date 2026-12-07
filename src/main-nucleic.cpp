// 核酸分块，Amber 外层力场：ModMM 扣除溶质，ModNonbonded 补回长程项
#include <iostream>
#include <memory>

#include "fragment/nucleic.h"
#include "main-cli.h"
#include "main-run.h"

auto main(int argc, char *argv[]) -> int {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    const auto opt = ParseCLI(argc, argv, SoluteKind::Nucleic);
    return main_run::Run(
        opt, main_run::ForceField::Amber,
        [](const OpenMM::System &solute, const auto &regions) {
            return std::make_unique<NucleicFragment>(solute, regions);
        });
}
