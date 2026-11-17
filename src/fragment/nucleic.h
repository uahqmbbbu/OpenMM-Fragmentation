#pragma once

#include <algorithm>
#include <map>
#include <stdexcept>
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

    auto BuildNonbondedPairs() -> void override {
        std::map<std::pair<int, int>, int> cover;
        for (const auto &frag : frags) {
            const auto &atoms = frag.atoms;
            const int sign = frag.type == FragmentType::CHAIN_OVERLAP ? -1 : 1;
            for (std::size_t a = 0; a + 1 < atoms.size(); ++a) {
                for (std::size_t b = a + 1; b < atoms.size(); ++b) {
                    if (atoms[a] == atoms[b]) { continue; }
                    cover[std::minmax(atoms[a], atoms[b])] += sign;
                }
            }
        }

        for (const auto &[ij, count] : cover) {
            if (count != 0 && count != 1) {
                throw std::runtime_error(
                    "NucleicFragment: invalid interaction pair " +
                    std::to_string(ij.first) + ", " +
                    std::to_string(ij.second));
            }
        }

        nb_i.clear();
        nb_j.clear();
        const int num_atoms = system.getNumParticles();
        for (int i = 0; i < num_atoms; ++i) {
            for (int j = i + 1; j < num_atoms; ++j) {
                const auto covered = cover.find({i, j});
                if (covered != cover.end() && covered->second != 0) {
                    continue;
                }
                nb_i.push_back(i);
                nb_j.push_back(j);
            }
        }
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
