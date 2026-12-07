// 蛋白分块（ACE-X-NME 减 NMA），Amber 外层力场：ModMM 扣除溶质，
// ModNonbonded 补回长程项
#include <iostream>
#include <memory>

#include "fragment/protein.h"
#include "fragment/protein_residues.h"
#include "main-cli.h"
#include "main-run.h"

auto main(int argc, char *argv[]) -> int {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    const auto opt = ParseCLI(argc, argv, SoluteKind::Protein);
    // 分块持有残基信息的引用，须活到 Run 结束
    ProteinResidueInfo info;
    return main_run::Run(
        opt, main_run::ForceField::Amber,
        [&opt, &info](const OpenMM::System &solute, const auto &regions) {
            info = ReadProteinResidueInfo(opt.residue_info,
                                          solute.getNumParticles());
            return std::make_unique<ProteinFragment>(solute, regions, info);
        });
}
