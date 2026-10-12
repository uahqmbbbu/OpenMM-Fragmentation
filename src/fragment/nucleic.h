#pragma once
#ifndef FRAGMENT_NUCLEIC_H
#define FRAGMENT_NUCLEIC_H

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
                    FragmentType::CHAIN_MAIN, 1, static_cast<int>(r), {}, {}};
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
                FragUnit frag{FragmentType::CHAIN_OVERLAP,
                              -1,
                              static_cast<int>(r),
                              {},
                              {}};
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
};

#endif
