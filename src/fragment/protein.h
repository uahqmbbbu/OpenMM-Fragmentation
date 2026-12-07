#pragma once

// 蛋白分块（MFCC）：以链中每个残基为中心取 ACE-X-NME 封端二肽，
// 相邻中心之间的重叠部分是 N-甲基乙酰胺（NMA），以 -1 扣除。
//
//   主片段 (+1)，中心残基 i = 1 … n-2（0 为 ACE，n-1 为 NME）:
//     前一残基 C、O、CA，CA 上另三个键（N、HA、CB / GLY 为 N、HA2、HA3）
//       各补一个封端 H，构成 ACE；前一残基本身是 ACE 时整体并入
//     残基 i 的全部原子
//     后一残基 N、H、CA，CA 上另三个键（HA、CB、C）各补一个封端 H，
//       PRO 没有 H，沿 N-CD 补一个封端 H，构成 NME；后一残基本身是 NME
//       时整体并入
//   重叠片段 (-1)，i = 1 … n-3:
//     CA_i、C_i、O_i、N_{i+1}、H_{i+1}、CA_{i+1}，封端方式同上
//
// 主片段的 kind 是中心残基的 Amino 类型，重叠片段为 ACE_NME，决定所用模型。

#include <string>
#include <utility>
#include <vector>

#include "fragment/basic.h"
#include "fragment/protein_residues.h"
#include "fragment/protein_topology.h"

class ProteinFragment : public Fragment {
  public:
    ProteinFragment(const OpenMM::System &system,
                    const std::vector<std::pair<int, int>> &regions,
                    const ProteinResidueInfo &info)
        : Fragment(system, regions), info(info) {}

    auto PreFrag() -> void override {
        auto [chains, graph] =
            protein_detail::BuildProteinChains(system, regions, info);
        bonds = std::move(graph);
        for (std::size_t i = 0; i < chains.size(); ++i) {
            BuildRegionFragments(static_cast<int>(i), chains[i]);
        }
    }

    [[nodiscard]] auto Name() const -> std::string override {
        return "ProteinFragment";
    }

  private:
    using Residue = protein_detail::Residue;
    using ResidueRole = protein_detail::ResidueRole;

    static constexpr double CHLength = 0.109;
    static constexpr double NHLength = 0.101;

    const ProteinResidueInfo &info;
    std::vector<std::vector<int>> bonds;

    // root 的键连原子中除 except 外的各补一个封端 H
    [[nodiscard]] auto CapsOn(int root, int except, double length) const
        -> GhostH {
        GhostH cap{.root = root, .con = {}, .blength = length};
        for (const int neighbor : bonds[root]) {
            if (neighbor != except) { cap.con.push_back(neighbor); }
        }
        return cap;
    }

    // 残基作为 ACE 一侧：C、O、CA，CA 上除 C 外的三个键补 H
    auto AppendAceSide(FragUnit &frag, const Residue &residue) const -> void {
        if (residue.role == ResidueRole::ACE) {
            frag.atoms.insert(frag.atoms.end(), residue.atoms.begin(),
                              residue.atoms.end());
            return;
        }
        frag.atoms.insert(frag.atoms.end(), {residue.c, residue.o, residue.ca});
        frag.addh.push_back(CapsOn(residue.ca, residue.c, CHLength));
    }

    // 残基作为 NME 一侧：N、H、CA，CA 上除 N 外的三个键补 H；
    // PRO 以 N-CD 方向的封端 H 代替 H
    auto AppendNmeSide(FragUnit &frag, const Residue &residue) const -> void {
        if (residue.role == ResidueRole::NME) {
            frag.atoms.insert(frag.atoms.end(), residue.atoms.begin(),
                              residue.atoms.end());
            return;
        }
        frag.atoms.push_back(residue.n);
        if (residue.h >= 0) {
            frag.atoms.push_back(residue.h);
        } else {
            frag.addh.push_back(GhostH{
                .root = residue.n, .con = {residue.cd}, .blength = NHLength});
        }
        frag.atoms.push_back(residue.ca);
        frag.addh.push_back(CapsOn(residue.ca, residue.n, CHLength));
    }

    auto CheckSize(const FragUnit &frag, int expected,
                   const Residue &residue) const -> void {
        int total = static_cast<int>(frag.atoms.size());
        for (const auto &cap : frag.addh) {
            total += static_cast<int>(cap.con.size());
        }
        if (total != expected) {
            throw std::runtime_error(
                "ProteinFragment: fragment centered at " +
                info.Describe(residue.index) + " has " + std::to_string(total) +
                " atoms, expected " + std::to_string(expected));
        }
    }

    auto BuildRegionFragments(int region, const protein_detail::Chain &chain)
        -> void {
        const auto &residues = chain.residues;
        const int count = static_cast<int>(residues.size());

        for (int ii = 1; ii <= count - 2; ++ii) {
            const auto &center = residues[ii];
            FragUnit frag{.type = FragmentType::CHAIN_MAIN,
                          .region = region,
                          .kind = static_cast<int>(center.amino)};
            AppendAceSide(frag, residues[ii - 1]);
            frag.atoms.insert(frag.atoms.end(), center.atoms.begin(),
                              center.atoms.end());
            AppendNmeSide(frag, residues[ii + 1]);
            CheckSize(
                frag,
                kAminoResidueAtoms[static_cast<std::size_t>(center.amino)] +
                    kCapAtoms,
                center);
            frags.push_back(std::move(frag));
        }

        for (int ii = 1; ii <= count - 3; ++ii) {
            FragUnit frag{.type = FragmentType::CHAIN_OVERLAP,
                          .region = region,
                          .kind = static_cast<int>(Amino::ACE_NME)};
            AppendAceSide(frag, residues[ii]);
            AppendNmeSide(frag, residues[ii + 1]);
            CheckSize(frag, kCapAtoms, residues[ii]);
            frags.push_back(std::move(frag));
        }
    }
};
