#pragma once

#include <string>
#include <utility>

#include "fragment/basic.h"
#include "fragment/nucleic_topology.h"

class NucleicFragment : public Fragment {
  public:
    using Fragment::Fragment;

    auto PreFrag() -> void override {
        const auto chains = nucleic_detail::BuildNucleicChains(system, regions);

        for (std::size_t i = 0; i < chains.size(); ++i) {
            const auto &chain = chains[i];
            const int offset = static_cast<int>(group2atom.size());
            group2atom.insert(group2atom.end(), chain.groups.begin(),
                              chain.groups.end());
            BuildRegionFragments(static_cast<int>(i), offset, chain);
        }
    }

    [[nodiscard]] auto Name() const -> std::string override {
        return "NucleicFragment";
    }

  private:
    static constexpr double OHLength = 0.098;
    static constexpr double CHLength = 0.109;

    auto BuildRegionFragments(int region, int offset,
                              const nucleic_detail::Chain &chain) -> void {
        const int count = static_cast<int>(chain.groups.size());

        for (int ii = 1; ii <= count - 2; ++ii) {
            FragUnit frag{.type = FragmentType::CHAIN_MAIN, .region = region};
            AppendGroup(frag, offset + ii - 1);
            AppendGroup(frag, offset + ii);
            AppendGroup(frag, offset + ii + 1);
            if (ii != 1) {
                frag.addh.push_back({chain.boundary_atoms[ii - 1].o3,
                                     {chain.boundary_atoms[ii - 2].c3},
                                     OHLength});
            }
            if (ii != count - 2) {
                frag.addh.push_back({chain.boundary_atoms[ii + 1].c3,
                                     {chain.boundary_atoms[ii + 2].o3},
                                     CHLength});
            }
            frags.push_back(std::move(frag));
        }

        for (int ii = 1; ii <= count - 3; ++ii) {
            FragUnit frag{.type = FragmentType::CHAIN_OVERLAP,
                          .region = region};
            AppendGroup(frag, offset + ii);
            AppendGroup(frag, offset + ii + 1);
            frag.addh.push_back({chain.boundary_atoms[ii].o3,
                                 {chain.boundary_atoms[ii - 1].c3},
                                 OHLength});
            frag.addh.push_back({chain.boundary_atoms[ii + 1].c3,
                                 {chain.boundary_atoms[ii + 2].o3},
                                 CHLength});
            frags.push_back(std::move(frag));
        }
    }
};
