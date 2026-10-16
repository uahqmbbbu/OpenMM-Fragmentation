#pragma once
#ifndef FRAGMENT_NUCLEIC_H
#define FRAGMENT_NUCLEIC_H

#include <map>
#include <string>

#include "fragment/basic.h"

// 核酸 EE-GMFCC 分块: 磷酸骨架在 O3' 处切断 (O3' 归入 5' 方向下一残基并
// 改名 OP3), 主体为残基三联体 {ii-1, ii, ii+1} (符号 +1), concap 为
// 残基二联体 {ii, ii+1} (符号 -1), 断键处按 GhostH 补氢
class NucleicFragment : public Fragment {
  public:
    using Fragment::Fragment;

    // 非 region 末端残基的 O3' 归入下一残基并改名 OP3
    auto AdjustAtomResidue(const int atom_idx, int &res) -> void override {
        if (topo.names[atom_idx] != "O3'") return;
        for (const auto &region : regions) {
            if (res == region.second) return;
        }
        ++res;
        topo.names[atom_idx] = "OP3";
    }

    auto PreFrag() -> void override {
        for (std::size_t r = 0; r < regions.size(); ++r) {
            const int res_begin = regions[r].first;
            const int res_end = regions[r].second;

            // 主体: 残基三联体 {ii-1, ii, ii+1}
            for (int ii = res_begin + 1; ii <= res_end - 1; ++ii) {
                FragUnit frag{
                    FragmentType::CHAIN_MAIN, static_cast<int>(r), {}, {}};
                AppendResidue(frag, ii - 1);
                AppendResidue(frag, ii);
                AppendResidue(frag, ii + 1);
                if (ii != res_begin + 1) {
                    frag.addh.push_back({FindAtomInNames(ii - 1, "OP3"),
                                         {FindAtomInNames(ii - 2, "C3'")},
                                         OHLength});
                }
                if (ii != res_end - 1) {
                    frag.addh.push_back({FindAtomInNames(ii + 1, "C3'"),
                                         {FindAtomInNames(ii + 2, "OP3")},
                                         CHLength});
                }
                frags.push_back(std::move(frag));
            }

            // concap: 残基二联体 {ii, ii+1}
            for (int ii = res_begin + 1; ii <= res_end - 2; ++ii) {
                FragUnit frag{
                    FragmentType::CHAIN_OVERLAP, static_cast<int>(r), {}, {}};
                AppendResidue(frag, ii);
                AppendResidue(frag, ii + 1);
                frag.addh.push_back({FindAtomInNames(ii, "OP3"),
                                     {FindAtomInNames(ii - 1, "C3'")},
                                     OHLength});
                frag.addh.push_back({FindAtomInNames(ii + 1, "C3'"),
                                     {FindAtomInNames(ii + 2, "OP3")},
                                     CHLength});
                frags.push_back(std::move(frag));
            }
        }
    }

    // 每个碎片里的实原子两两成对, 按碎片符号 (+1 主体 / -1 重叠) 累加.
    // 三联体减相邻二联体后, 净计数正好为 1 的对是残基内部与相隔 1、2
    // 个残基的对, 这些要从经典非键里扣掉; 更远的对净计数为 0.
    auto BuildDeductPairs() -> void override {
        std::map<std::pair<int, int>, int> cover;

        for (const auto &frag : frags) {
            const auto &atoms = frag.atoms;
            const int sign = frag.type == FragmentType::CHAIN_OVERLAP ? -1 : 1;

            for (std::size_t a = 0; a + 1 < atoms.size(); ++a) {
                for (std::size_t b = a + 1; b < atoms.size(); ++b) {
                    if (atoms[a] == atoms[b]) { continue; }
                    const auto [ls, hs] = std::minmax(atoms[a], atoms[b]);
                    cover[{ls, hs}] += sign;
                }
            }
        }

        deduct_i.clear();
        deduct_j.clear();
        for (const auto &[ij, count] : cover) {
            if (count == 0) { continue; }
            if (count > 1) {
                throw std::runtime_error(
                    "NucleicFragment: invalid interaction pair " +
                    std::to_string(ij.first) + ", " +
                    std::to_string(ij.second));
            }
            deduct_i.push_back(ij.first);
            deduct_j.push_back(ij.second);
        }
    }
};

#endif
