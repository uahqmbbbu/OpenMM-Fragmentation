#pragma once

#include <algorithm>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fragment/basic.h"

#include <openmm/CustomBondForce.h>
#include <openmm/HarmonicBondForce.h>

namespace nucleic_detail {

using Edge = std::pair<int, int>;

struct Link {
    int upstream;
    int downstream;
    int c3;
    int o3;
};

struct GroupBoundaryAtoms {
    int c3 = -1;
    int o3 = -1;
};

struct Chain {
    std::vector<std::vector<int>> groups;
    std::vector<GroupBoundaryAtoms> boundary_atoms;
};

class ChainBuilder {
  public:
    ChainBuilder(const OpenMM::System &system,
                 const std::vector<std::pair<int, int>> &regions)
        : system(system), regions(regions), N(system.getNumParticles()) {}

    auto Build() -> std::vector<Chain>;

  private:
    const OpenMM::System &system;
    const std::vector<std::pair<int, int>> &regions;
    const int N;

    std::vector<std::vector<int>> bonds;

    auto ValidateRegionsCoverage() const -> void;
    auto BuildBondGraph() -> std::vector<std::vector<int>>;
    auto BuildChain(int region) -> Chain;

    [[nodiscard]] auto HeavyDegree(int atom) const -> int {
        return static_cast<int>(std::count_if(
            bonds[atom].begin(), bonds[atom].end(),
            [&](int neighbor) { return IsHeavyAtom(system, neighbor); }));
    }

    [[nodiscard]] auto FindNucleicConnect(const std::vector<char> &selected)
        -> std::vector<Link>;
    [[nodiscard]] auto BuildGroups(const std::vector<char> &selected,
                                   std::vector<Link> &links) const
        -> std::vector<std::vector<int>>;
    [[nodiscard]] auto OrderGroups(const std::vector<std::vector<int>> &groups,
                                   const std::vector<Link> &links,
                                   int region) const -> std::vector<int>;
};

inline auto ChainBuilder::Build() -> std::vector<Chain> {
    if (N == 0) {
        throw std::runtime_error("NucleicFragment: empty solute System");
    }
    if (regions.empty()) {
        throw std::runtime_error(
            "NucleicFragment: empty assigned solute region");
    }

    ValidateRegionsCoverage();

    bonds = BuildBondGraph();

    std::vector<Chain> chains;
    chains.reserve(regions.size());
    for (std::size_t region = 0; region < regions.size(); ++region) {
        chains.push_back(BuildChain(static_cast<int>(region)));
    }
    return chains;
}

inline auto ChainBuilder::ValidateRegionsCoverage() const -> void {
    std::vector<int> coverage(N, 0);

    for (std::size_t region = 0; region < regions.size(); ++region) {
        const auto [begin, end] = regions[region];

        if (begin < 0 || end < begin || end >= N) {
            throw std::runtime_error("NucleicFragment: invalid atom region " +
                                     std::to_string(region + 1));
        }
        for (int atom = begin; atom <= end; ++atom) { ++coverage[atom]; }
    }

    for (int atom = 0; atom < N; ++atom) {
        if (coverage[atom] != 1) {
            throw std::runtime_error(
                "NucleicFragment: regions must cover every solute atom "
                "exactly once");
        }
    }
}

inline auto ChainBuilder::BuildBondGraph() -> std::vector<std::vector<int>> {
    std::set<Edge> custom_bonds;
    std::set<Edge> harmonic_bonds;

    for (int i = 0; i < system.getNumForces(); ++i) {
        const auto &force = system.getForce(i);
        if (const auto *custom =
                dynamic_cast<const OpenMM::CustomBondForce *>(&force)) {
            for (int bond = 0; bond < custom->getNumBonds(); ++bond) {
                int a, b;
                std::vector<double> parameters;
                custom->getBondParameters(bond, a, b, parameters);
                custom_bonds.insert(std::minmax(a, b));
            }
        } else if (const auto *harmonic =
                       dynamic_cast<const OpenMM::HarmonicBondForce *>(
                           &force)) {
            for (int bond = 0; bond < harmonic->getNumBonds(); ++bond) {
                int a, b;
                double length, strength;
                harmonic->getBondParameters(bond, a, b, length, strength);
                harmonic_bonds.insert(std::minmax(a, b));
            }
        }
    }

    const auto &unique_bonds =
        custom_bonds.empty() ? harmonic_bonds : custom_bonds;
    std::vector<std::vector<int>> graph(N);
    for (const auto &[a, b] : unique_bonds) {
        graph[a].push_back(b);
        graph[b].push_back(a);
    }
    return graph;
}

inline auto ChainBuilder::BuildChain(int region) -> Chain {
    std::vector<char> atom_in_region(N, 0);
    const auto [begin, end] = regions[region];
    for (int atom = begin; atom <= end; ++atom) { atom_in_region[atom] = 1; }

    auto links = FindNucleicConnect(atom_in_region);
    auto groups = BuildGroups(atom_in_region, links);

    const auto order = OrderGroups(groups, links, region);
    if (order.size() < 3) {
        throw std::runtime_error("NucleicFragment: region " +
                                 std::to_string(region + 1) +
                                 " needs at least three nucleotides");
    }

    std::vector<GroupBoundaryAtoms> boundary_atoms(groups.size());
    for (const auto &link : links) {
        boundary_atoms[link.upstream].c3 = link.c3;
        boundary_atoms[link.downstream].o3 = link.o3;
    }

    Chain chain;
    chain.groups.resize(order.size());
    chain.boundary_atoms.resize(order.size());
    std::transform(order.begin(), order.end(), chain.groups.begin(),
                   [&](int group) { return std::move(groups[group]); });
    std::transform(order.begin(), order.end(), chain.boundary_atoms.begin(),
                   [&](int group) { return boundary_atoms[group]; });
    return chain;
}

inline auto ChainBuilder::FindNucleicConnect(const std::vector<char> &selected)
    -> std::vector<Link> {
    std::vector<Link> links;

    auto IsC3Prime = [&](const int carbon) -> bool {
        if (!IsCarbon(system, carbon) || HeavyDegree(carbon) != 3) {
            return false;
        }
        return std::count_if(bonds[carbon].begin(), bonds[carbon].end(),
                             [&](int neighbor) {
                                 return IsCarbon(system, neighbor);
                             }) == 2;
    };

    for (int oxygen = 0; oxygen < N; ++oxygen) {
        if (!selected[oxygen] || !IsOxygen(system, oxygen) ||
            HeavyDegree(oxygen) != 2) {
            continue;
        }

        for (const int phosphorus : bonds[oxygen]) {
            if (!selected[phosphorus] || !IsPhosphorus(system, phosphorus)) {
                continue;
            }

            for (const int carbon : bonds[oxygen]) {
                if (!selected[carbon] || !IsC3Prime(carbon)) { continue; }

                links.push_back({-1, -1, carbon, oxygen});
            }
        }
    }
    return links;
}

inline auto ChainBuilder::BuildGroups(const std::vector<char> &selected,
                                      std::vector<Link> &links) const
    -> std::vector<std::vector<int>> {
    std::set<Edge> cut_edges;
    for (const auto &link : links) {
        cut_edges.insert(std::minmax(link.c3, link.o3));
    }

    std::vector<int> atom_group(N, -1);
    std::vector<std::vector<int>> groups;

    for (int start = 0; start < N; ++start) {
        if (!selected[start] || atom_group[start] >= 0) { continue; }

        const int group_id = static_cast<int>(groups.size());
        std::vector<int> group;
        std::queue<int> bfs_queue;

        atom_group[start] = group_id;
        bfs_queue.push(start);

        while (!bfs_queue.empty()) {
            const int atom = bfs_queue.front();
            group.push_back(atom);
            bfs_queue.pop();

            for (const int neighbor : bonds[atom]) {
                if (!selected[neighbor] || atom_group[neighbor] >= 0 ||
                    cut_edges.count(std::minmax(atom, neighbor)) > 0) {
                    continue;
                }
                atom_group[neighbor] = group_id;
                bfs_queue.push(neighbor);
            }
        }
        std::sort(group.begin(), group.end());
        groups.push_back(std::move(group));
    }

    for (auto &link : links) {
        link.upstream = atom_group[link.c3];
        link.downstream = atom_group[link.o3];
    }
    return groups;
}

inline auto
ChainBuilder::OrderGroups(const std::vector<std::vector<int>> &groups,
                          const std::vector<Link> &links, int region) const
    -> std::vector<int> {
    const auto link_count = links.size();
    std::vector<int> prev_group(groups.size(), -1);
    std::vector<int> post_group(groups.size(), -1);

    for (const auto &link : links) {
        if (post_group[link.upstream] >= 0 ||
            prev_group[link.downstream] >= 0) {
            throw std::runtime_error(
                "NucleicFragment: branched backbone in region " +
                std::to_string(region + 1));
        }
        post_group[link.upstream] = link.downstream;
        prev_group[link.downstream] = link.upstream;
    }

    int first_group = -1;
    for (std::size_t group = 0; group < groups.size(); ++group) {
        if (prev_group[group] >= 0) { continue; }
        if (first_group >= 0) {
            throw std::runtime_error(
                "NucleicFragment: region " + std::to_string(region + 1) +
                " is not one connected nucleic acid chain (groups=" +
                std::to_string(groups.size()) +
                ", links=" + std::to_string(link_count) + ")");
        }
        first_group = static_cast<int>(group);
    }
    if (first_group < 0) {
        throw std::runtime_error("NucleicFragment: cyclic backbone in region " +
                                 std::to_string(region + 1));
    }

    std::vector<int> order;
    for (int group = first_group; group >= 0; group = post_group[group]) {
        order.push_back(group);
    }

    if (order.size() != groups.size()) {
        throw std::runtime_error(
            "NucleicFragment: disconnected nucleotides in region " +
            std::to_string(region + 1));
    }
    return order;
}

inline auto BuildNucleicChains(const OpenMM::System &system,
                               const std::vector<std::pair<int, int>> &regions)
    -> std::vector<Chain> {
    return ChainBuilder(system, regions).Build();
}

} // namespace nucleic_detail
