#pragma once

// 蛋白链识别：残基归属与残基类型取自残基信息文件，骨架原子（N、H、CA、
// C、O，PRO 的 CD）由键图确定，不依赖原子命名习惯。
//
// 每个 region 必须恰好是一条 ACE-残基…-NME 肽链：残基之间只允许肽键
// C-N，二硫键等其他跨残基的键、未封端的末端、不在模型集合中的残基或
// 质子化态都直接报错。

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "fragment/basic.h"
#include "fragment/protein_residues.h"

namespace protein_detail {

enum class ResidueRole : std::uint8_t { ACE, AMINO, NME };

struct Residue {
    ResidueRole role = ResidueRole::AMINO;
    Amino amino = Amino::ACE_NME;
    int index = -1; // 残基信息中的紧凑序号
    std::vector<int> atoms;

    // 骨架原子；ACE 只有 c，NME 只有 n
    int n = -1;
    int h = -1;  // N 上的氢，PRO 没有
    int cd = -1; // PRO 中与 N 成键的 CD
    int ca = -1;
    int c = -1;
    int o = -1;
};

struct Chain {
    std::vector<Residue> residues;
};

class ChainBuilder {
  public:
    ChainBuilder(const OpenMM::System &system,
                 const std::vector<std::pair<int, int>> &regions,
                 const ProteinResidueInfo &info)
        : system(system), regions(regions), info(info),
          N(system.getNumParticles()) {}

    auto Build() -> std::vector<Chain>;

    std::vector<std::vector<int>> bonds;

  private:
    const OpenMM::System &system;
    const std::vector<std::pair<int, int>> &regions;
    const ProteinResidueInfo &info;
    const int N;

    struct Link {
        int upstream;   // 提供 C 的残基
        int downstream; // 提供 N 的残基
        int c;
        int n;
    };

    auto BuildGraph() -> void;
    auto BuildChain(int region) -> Chain;
    [[nodiscard]] auto CollectResidues(int region) const -> std::vector<int>;
    [[nodiscard]] auto FindLinks(int region) const -> std::vector<Link>;
    auto ClassifyResidue(Residue &residue) const -> void;
    auto CheckAtomCount(const Residue &residue) const -> void;
    auto FindBackbone(Residue &residue) const -> void;

    [[nodiscard]] auto Where(int atom) const -> std::string {
        return info.Describe(info.atom_residue[atom]) + " atom " +
               info.atom_names[atom] + " (" + std::to_string(atom) + ")";
    }

    [[nodiscard]] auto HeavyDegree(int atom) const -> int {
        return static_cast<int>(
            std::ranges::count_if(bonds[atom], [&](int neighbor) {
                return IsHeavyAtom(system, neighbor);
            }));
    }

    // atom 在同一残基内满足条件的键连原子
    template <typename Pred>
    [[nodiscard]] auto NeighborsInResidue(int atom, Pred pred) const
        -> std::vector<int> {
        std::vector<int> result;
        for (const int neighbor : bonds[atom]) {
            if (info.atom_residue[neighbor] == info.atom_residue[atom] &&
                pred(neighbor)) {
                result.push_back(neighbor);
            }
        }
        return result;
    }
};

inline auto ChainBuilder::Build() -> std::vector<Chain> {
    if (N == 0) {
        throw std::runtime_error("ProteinFragment: empty solute System");
    }
    if (regions.empty()) {
        throw std::runtime_error(
            "ProteinFragment: empty assigned solute region");
    }
    if (static_cast<int>(info.atom_residue.size()) != N) {
        throw std::runtime_error(
            "ProteinFragment: residue info does not match the solute System");
    }

    ValidateRegionsCoverage("ProteinFragment", N, regions);
    BuildGraph();

    std::vector<Chain> chains;
    chains.reserve(regions.size());
    for (std::size_t region = 0; region < regions.size(); ++region) {
        chains.push_back(BuildChain(static_cast<int>(region)));
    }
    return chains;
}

// 键图之外再并入只涉及一个氢的约束：溶质 System 使用 HBonds 约束时，
// X-H 键只出现在约束里。每个氢必须恰有一个键连原子，HAngles 等约束
// 会让氢多出邻居而报错。
inline auto ChainBuilder::BuildGraph() -> void {
    bonds = BuildBondGraph(system);
    for (int i = 0; i < system.getNumConstraints(); ++i) {
        int a, b;
        double distance;
        system.getConstraintParameters(i, a, b, distance);
        if (IsHeavyAtom(system, a) == IsHeavyAtom(system, b)) { continue; }
        if (std::ranges::find(bonds[a], b) != bonds[a].end()) { continue; }
        bonds[a].push_back(b);
        bonds[b].push_back(a);
    }

    for (int atom = 0; atom < N; ++atom) {
        if (IsHeavyAtom(system, atom) || bonds[atom].size() == 1) { continue; }
        throw std::runtime_error(
            "ProteinFragment: hydrogen " + Where(atom) + " has " +
            std::to_string(bonds[atom].size()) +
            " bonded atoms; every hydrogen needs exactly one bond "
            "(a bond force term or an HBonds constraint)");
    }
}

inline auto ChainBuilder::BuildChain(int region) -> Chain {
    const std::string where = "region " + std::to_string(region + 1);
    const auto residue_ids = CollectResidues(region);
    const auto links = FindLinks(region);

    // 局部序号：residue_ids 中的位置
    auto local = [&](int residue) {
        return static_cast<int>(std::ranges::find(residue_ids, residue) -
                                residue_ids.begin());
    };
    const auto count = static_cast<int>(residue_ids.size());
    std::vector<int> prev(count, -1);
    std::vector<int> next(count, -1);
    std::vector<int> c_atom(count, -1);
    std::vector<int> n_atom(count, -1);
    for (const auto &link : links) {
        const int up = local(link.upstream);
        const int down = local(link.downstream);
        if (next[up] >= 0 || prev[down] >= 0) {
            throw std::runtime_error("ProteinFragment: branched backbone at " +
                                     info.Describe(link.downstream) + " in " +
                                     where);
        }
        next[up] = down;
        prev[down] = up;
        c_atom[up] = link.c;
        n_atom[down] = link.n;
    }

    const auto starts = std::ranges::count(prev, -1);
    if (starts != 1) {
        throw std::runtime_error(
            "ProteinFragment: " + where +
            (starts == 0 ? " has a cyclic backbone"
                         : " is not one connected peptide chain (" +
                               std::to_string(starts) + " pieces)"));
    }

    Chain chain;
    const int first =
        static_cast<int>(std::ranges::find(prev, -1) - prev.begin());
    for (int k = first; k >= 0; k = next[k]) {
        Residue residue;
        residue.index = residue_ids[k];
        residue.c = c_atom[k];
        residue.n = n_atom[k];
        chain.residues.push_back(std::move(residue));
    }
    if (static_cast<int>(chain.residues.size()) != count) {
        throw std::runtime_error("ProteinFragment: " + where +
                                 " has a cyclic or disconnected backbone");
    }

    for (std::size_t k = 0; k < chain.residues.size(); ++k) {
        auto &residue = chain.residues[k];
        ClassifyResidue(residue);

        const bool is_first = k == 0;
        const bool is_last = k + 1 == chain.residues.size();
        const auto expected = is_first  ? ResidueRole::ACE
                              : is_last ? ResidueRole::NME
                                        : ResidueRole::AMINO;
        if (residue.role == expected) { continue; }

        std::string message = "ProteinFragment: " + where;
        if (is_first) {
            message += " starts with ";
        } else if (is_last) {
            message += " ends with ";
        } else {
            message += " has a cap inside the chain: ";
        }
        message += info.Describe(residue.index);
        if (is_first) {
            message += "; the N-terminus must be capped with ACE";
        } else if (is_last) {
            message += "; the C-terminus must be capped with NME";
        }
        throw std::runtime_error(message);
    }
    if (chain.residues.size() < 3) {
        throw std::runtime_error("ProteinFragment: " + where +
                                 " needs at least one residue between "
                                 "ACE and NME");
    }

    for (auto &residue : chain.residues) {
        CheckAtomCount(residue);
        FindBackbone(residue);
    }
    return chain;
}

// region 内的残基，每个残基必须整体落在这个 region 中
inline auto ChainBuilder::CollectResidues(int region) const
    -> std::vector<int> {
    const auto [begin, end] = regions[region];
    std::vector<int> residues;
    for (int atom = begin; atom <= end; ++atom) {
        const int residue = info.atom_residue[atom];
        if (std::ranges::find(residues, residue) == residues.end()) {
            residues.push_back(residue);
        }
    }

    std::vector<int> atoms_in_region(info.residue_names.size(), 0);
    std::vector<int> atoms_total(info.residue_names.size(), 0);
    for (int atom = 0; atom < N; ++atom) {
        ++atoms_total[info.atom_residue[atom]];
        if (atom >= begin && atom <= end) {
            ++atoms_in_region[info.atom_residue[atom]];
        }
    }
    for (const int residue : residues) {
        if (atoms_in_region[residue] != atoms_total[residue]) {
            throw std::runtime_error(
                "ProteinFragment: residue " + info.Describe(residue) +
                " is split across regions; region " +
                std::to_string(region + 1) + " must contain whole residues");
        }
    }
    return residues;
}

// 跨残基的键只允许肽键 C-N
inline auto ChainBuilder::FindLinks(int region) const -> std::vector<Link> {
    const auto [begin, end] = regions[region];
    std::vector<Link> links;
    for (int a = begin; a <= end; ++a) {
        for (const int b : bonds[a]) {
            const int residue_a = info.atom_residue[a];
            const int residue_b = info.atom_residue[b];
            if (residue_a == residue_b) { continue; }

            if (IsSulfur(system, a) && IsSulfur(system, b)) {
                throw std::runtime_error(
                    "ProteinFragment: disulfide bond between " + Where(a) +
                    " and " + Where(b) + " is not supported");
            }
            if (b < begin || b > end) {
                throw std::runtime_error(
                    "ProteinFragment: bond between " + Where(a) + " and " +
                    Where(b) +
                    " crosses regions; each region must be one "
                    "separate chain");
            }
            if (b < a) { continue; }

            const bool a_is_c = IsCarbon(system, a) && IsNitrogen(system, b);
            const bool b_is_c = IsCarbon(system, b) && IsNitrogen(system, a);
            if (!a_is_c && !b_is_c) {
                throw std::runtime_error(
                    "ProteinFragment: unsupported bond between residues: " +
                    Where(a) + " - " + Where(b));
            }
            const int c = a_is_c ? a : b;
            const int n = a_is_c ? b : a;
            links.push_back({info.atom_residue[c], info.atom_residue[n], c, n});
        }
    }
    return links;
}

inline auto ChainBuilder::ClassifyResidue(Residue &residue) const -> void {
    const auto &name = info.residue_names[residue.index];
    if (name == "ACE") {
        residue.role = ResidueRole::ACE;
        residue.amino = Amino::ACE_NME;
    } else if (name == "NME") {
        residue.role = ResidueRole::NME;
        residue.amino = Amino::ACE_NME;
    } else if (const auto amino = AminoFromResidueName(name)) {
        residue.role = ResidueRole::AMINO;
        residue.amino = *amino;
    } else {
        std::string supported = "ACE NME HID HIE";
        for (std::size_t i = 1; i < kAminoCount; ++i) {
            supported += " " + std::string(kAminoNames[i]);
        }
        throw std::runtime_error("ProteinFragment: unsupported residue " +
                                 info.Describe(residue.index) +
                                 "; supported: " + supported);
    }

    for (int atom = 0; atom < N; ++atom) {
        if (info.atom_residue[atom] == residue.index) {
            residue.atoms.push_back(atom);
        }
    }
}

// 原子数对应模型训练时的质子化态；末端检查之后进行，未封端的链先报末端
inline auto ChainBuilder::CheckAtomCount(const Residue &residue) const -> void {
    const int expected =
        kAminoResidueAtoms[static_cast<std::size_t>(residue.amino)];
    if (static_cast<int>(residue.atoms.size()) != expected) {
        throw std::runtime_error(
            "ProteinFragment: residue " + info.Describe(residue.index) +
            " has " + std::to_string(residue.atoms.size()) +
            " atoms, expected " + std::to_string(expected) +
            " (models cover ASP/GLU deprotonated, LYS/ARG protonated, "
            "neutral HIS, CYS with HG)");
    }
}

// 由肽键原子出发确定骨架：C 上的端基 O 与 CA，N 上的 H（PRO 为 CD）
inline auto ChainBuilder::FindBackbone(Residue &residue) const -> void {
    if (residue.role != ResidueRole::AMINO) { return; }
    const auto name = info.Describe(residue.index);
    auto require_one = [&](const std::vector<int> &atoms,
                           const std::string &what) {
        if (atoms.size() != 1) {
            throw std::runtime_error("ProteinFragment: residue " + name +
                                     " has " + std::to_string(atoms.size()) +
                                     " candidates for " + what);
        }
        return atoms.front();
    };

    residue.o =
        require_one(NeighborsInResidue(residue.c,
                                       [&](int atom) {
                                           return IsOxygen(system, atom) &&
                                                  HeavyDegree(atom) == 1;
                                       }),
                    "carbonyl O");
    residue.ca = require_one(
        NeighborsInResidue(residue.c,
                           [&](int atom) { return IsCarbon(system, atom); }),
        "CA bonded to C");
    if (std::ranges::find(bonds[residue.ca], residue.n) ==
        bonds[residue.ca].end()) {
        throw std::runtime_error("ProteinFragment: residue " + name +
                                 " has no N-CA bond");
    }
    if (bonds[residue.ca].size() != 4) {
        throw std::runtime_error("ProteinFragment: CA of residue " + name +
                                 " does not have four bonded atoms");
    }

    const auto hydrogens = NeighborsInResidue(
        residue.n, [&](int atom) { return !IsHeavyAtom(system, atom); });
    if (residue.amino == Amino::PRO) {
        if (!hydrogens.empty()) {
            throw std::runtime_error("ProteinFragment: PRO " + name +
                                     " has a hydrogen on N");
        }
        residue.cd =
            require_one(NeighborsInResidue(residue.n,
                                           [&](int atom) {
                                               return atom != residue.ca &&
                                                      IsHeavyAtom(system, atom);
                                           }),
                        "CD bonded to N");
    } else {
        residue.h = require_one(hydrogens, "H bonded to N");
    }
    if (bonds[residue.n].size() != 3) {
        throw std::runtime_error("ProteinFragment: N of residue " + name +
                                 " does not have three bonded atoms");
    }
}

inline auto BuildProteinChains(const OpenMM::System &system,
                               const std::vector<std::pair<int, int>> &regions,
                               const ProteinResidueInfo &info)
    -> std::pair<std::vector<Chain>, std::vector<std::vector<int>>> {
    ChainBuilder builder(system, regions, info);
    auto chains = builder.Build();
    return {std::move(chains), std::move(builder.bonds)};
}

} // namespace protein_detail
