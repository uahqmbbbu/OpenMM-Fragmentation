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
    int phosphorus;
};

struct EndAtoms {
    int c3 = -1;
    int o3 = -1;
};

struct Chain {
    std::vector<std::vector<int>> groups;
    std::vector<EndAtoms> c3_o3_atoms;
};

class ChainBuilder {
  public:
    ChainBuilder(const OpenMM::System &system,
                 const std::vector<std::pair<int, int>> &regions)
        : system(system), regions(regions) {}

    auto Build() -> std::vector<Chain>;

  private:
    const OpenMM::System &system;
    const std::vector<std::pair<int, int>> &regions;
    std::vector<std::vector<int>> bonds;
    std::set<Edge> cut_edges;

    [[nodiscard]] static auto OrderedEdge(int a, int b) -> Edge;
    [[nodiscard]] auto HeavyDegree(int atom) const -> int;
    auto ValidateRegions() const -> void;
    auto BuildBondGraph() -> void;
    auto FindLinks(const std::vector<char> &selected) -> std::vector<Link>;
    auto BuildGroups(const std::vector<char> &selected,
                     std::vector<Link> &links) const
        -> std::vector<std::vector<int>>;
    auto OrderGroups(const std::vector<std::vector<int>> &groups,
                     const std::vector<Link> &links, int region) const
        -> std::vector<int>;
    auto FindTerminalEnd(const std::vector<int> &group,
                         const std::vector<char> &selected) const -> EndAtoms;
    auto BuildChain(int region) -> Chain;
};

inline auto ChainBuilder::Build() -> std::vector<Chain> {
    if (system.getNumParticles() == 0) {
        throw std::runtime_error("NucleicFragment: empty solute System");
    }
    if (regions.empty()) {
        throw std::runtime_error(
            "NucleicFragment: empty assigned solute region");
    }
    ValidateRegions();
    BuildBondGraph();

    std::vector<Chain> chains;
    chains.reserve(regions.size());
    for (std::size_t region = 0; region < regions.size(); ++region) {
        chains.push_back(BuildChain(static_cast<int>(region)));
    }
    return chains;
}

inline auto ChainBuilder::OrderedEdge(int a, int b) -> Edge {
    return std::minmax(a, b);
}

inline auto ChainBuilder::HeavyDegree(int atom) const -> int {
    return static_cast<int>(std::count_if(
        bonds[atom].begin(), bonds[atom].end(),
        [&](int neighbor) { return IsHeavyAtom(system, neighbor); }));
}

inline auto ChainBuilder::ValidateRegions() const -> void {
    const int atom_count = system.getNumParticles();
    std::vector<int> coverage(atom_count, 0);
    for (std::size_t region = 0; region < regions.size(); ++region) {
        const auto [begin, end] = regions[region];
        if (begin < 0 || end < begin || end >= atom_count) {
            throw std::runtime_error("NucleicFragment: invalid atom region " +
                                     std::to_string(region + 1));
        }
        for (int atom = begin; atom <= end; ++atom) { ++coverage[atom]; }
    }
    for (int atom = 0; atom < atom_count; ++atom) {
        if (coverage[atom] != 1) {
            throw std::runtime_error(
                "NucleicFragment: regions must cover every solute atom "
                "exactly once");
        }
    }
}

inline auto ChainBuilder::BuildBondGraph() -> void {
    bonds.assign(system.getNumParticles(), {});
    std::set<Edge> unique_bonds;

    for (int i = 0; i < system.getNumForces(); ++i) {
        const auto *custom = dynamic_cast<const OpenMM::CustomBondForce *>(
            &system.getForce(i));
        if (custom == nullptr) { continue; }
        for (int bond = 0; bond < custom->getNumBonds(); ++bond) {
            int a, b;
            std::vector<double> parameters;
            custom->getBondParameters(bond, a, b, parameters);
            unique_bonds.insert(OrderedEdge(a, b));
        }
    }

    if (unique_bonds.empty()) {
        for (int i = 0; i < system.getNumForces(); ++i) {
            const auto *harmonic =
                dynamic_cast<const OpenMM::HarmonicBondForce *>(
                    &system.getForce(i));
            if (harmonic == nullptr) { continue; }
            for (int bond = 0; bond < harmonic->getNumBonds(); ++bond) {
                int a, b;
                double length, strength;
                harmonic->getBondParameters(bond, a, b, length, strength);
                unique_bonds.insert(OrderedEdge(a, b));
            }
        }
    }

    for (const auto &[a, b] : unique_bonds) {
        bonds[a].push_back(b);
        bonds[b].push_back(a);
    }
    cut_edges.clear();
}

inline auto ChainBuilder::FindLinks(const std::vector<char> &selected)
    -> std::vector<Link> {
    std::vector<Link> links;
    for (int oxygen = 0; oxygen < system.getNumParticles(); ++oxygen) {
        if (!selected[oxygen] || !IsOxygen(system, oxygen) ||
            HeavyDegree(oxygen) != 2) {
            continue;
        }
        for (const int phosphorus : bonds[oxygen]) {
            if (!selected[phosphorus] || !IsPhosphorus(system, phosphorus)) {
                continue;
            }
            for (const int carbon : bonds[oxygen]) {
                if (carbon == phosphorus || !selected[carbon] ||
                    !IsCarbon(system, carbon) || HeavyDegree(carbon) != 3) {
                    continue;
                }
                links.push_back({-1, -1, carbon, oxygen, phosphorus});
                cut_edges.insert(OrderedEdge(carbon, oxygen));
            }
        }
    }
    return links;
}

inline auto ChainBuilder::BuildGroups(const std::vector<char> &selected,
                                      std::vector<Link> &links) const
    -> std::vector<std::vector<int>> {
    std::vector<int> component(system.getNumParticles(), -1);
    std::vector<std::vector<int>> groups;
    for (int start = 0; start < system.getNumParticles(); ++start) {
        if (!selected[start] || component[start] >= 0) { continue; }
        const int id = static_cast<int>(groups.size());
        groups.emplace_back();
        std::queue<int> pending;
        pending.push(start);
        component[start] = id;
        while (!pending.empty()) {
            const int atom = pending.front();
            pending.pop();
            groups[id].push_back(atom);
            for (const int neighbor : bonds[atom]) {
                if (!selected[neighbor] || component[neighbor] >= 0 ||
                    cut_edges.count(OrderedEdge(atom, neighbor)) > 0) {
                    continue;
                }
                component[neighbor] = id;
                pending.push(neighbor);
            }
        }
        std::sort(groups[id].begin(), groups[id].end());
    }

    for (auto &link : links) {
        link.upstream = component[link.c3];
        link.downstream = component[link.o3];
        if (link.upstream == link.downstream ||
            component[link.phosphorus] != link.downstream) {
            throw std::runtime_error(
                "NucleicFragment: inconsistent backbone linkage");
        }
    }
    return groups;
}

inline auto ChainBuilder::OrderGroups(
    const std::vector<std::vector<int>> &groups,
    const std::vector<Link> &links, int region) const -> std::vector<int> {
    const auto link_count = links.size();
    std::vector<int> incoming(groups.size(), -1);
    std::vector<int> outgoing(groups.size(), -1);
    for (const auto &link : links) {
        if (link.upstream < 0 || link.downstream < 0 ||
            link.upstream >= static_cast<int>(groups.size()) ||
            link.downstream >= static_cast<int>(groups.size())) {
            throw std::runtime_error(
                "NucleicFragment: linkage outside nucleotide groups");
        }
        if (outgoing[link.upstream] >= 0 || incoming[link.downstream] >= 0) {
            throw std::runtime_error(
                "NucleicFragment: branched backbone in region " +
                std::to_string(region + 1));
        }
        outgoing[link.upstream] = link.downstream;
        incoming[link.downstream] = link.upstream;
    }

    int start = -1;
    for (std::size_t group = 0; group < groups.size(); ++group) {
        if (incoming[group] >= 0) { continue; }
        if (start >= 0) {
            throw std::runtime_error(
                "NucleicFragment: region " + std::to_string(region + 1) +
                " is not one connected nucleic acid chain (groups=" +
                std::to_string(groups.size()) +
                ", links=" + std::to_string(link_count) + ")");
        }
        start = static_cast<int>(group);
    }
    if (start < 0) {
        throw std::runtime_error("NucleicFragment: cyclic backbone in region " +
                                 std::to_string(region + 1));
    }

    std::vector<int> order;
    std::vector<char> visited(groups.size(), 0);
    for (int group = start; group >= 0; group = outgoing[group]) {
        if (visited[group]) {
            throw std::runtime_error(
                "NucleicFragment: cyclic backbone in region " +
                std::to_string(region + 1));
        }
        visited[group] = 1;
        order.push_back(group);
    }
    if (order.size() != groups.size()) {
        throw std::runtime_error(
            "NucleicFragment: disconnected nucleotides in region " +
            std::to_string(region + 1));
    }
    return order;
}

inline auto ChainBuilder::FindTerminalEnd(
    const std::vector<int> &group, const std::vector<char> &selected) const
    -> EndAtoms {
    EndAtoms result;
    for (const int oxygen : group) {
        const int selected_heavy_degree = static_cast<int>(std::count_if(
            bonds[oxygen].begin(), bonds[oxygen].end(), [&](int neighbor) {
                return selected[neighbor] && IsHeavyAtom(system, neighbor);
            }));
        if (!IsOxygen(system, oxygen) || selected_heavy_degree != 1) {
            continue;
        }
        for (const int carbon : bonds[oxygen]) {
            if (!selected[carbon] || !IsCarbon(system, carbon) ||
                HeavyDegree(carbon) != 3) {
                continue;
            }
            if (result.o3 >= 0) {
                throw std::runtime_error(
                    "NucleicFragment: ambiguous terminal O3' atom");
            }
            result = {carbon, oxygen};
        }
    }
    return result;
}

inline auto ChainBuilder::BuildChain(int region) -> Chain {
    std::vector<char> selected(system.getNumParticles(), 0);
    const auto [begin, end] = regions[region];
    for (int atom = begin; atom <= end; ++atom) { selected[atom] = 1; }

    auto links = FindLinks(selected);
    auto components = BuildGroups(selected, links);
    const auto order = OrderGroups(components, links, region);
    if (order.size() < 3) {
        throw std::runtime_error("NucleicFragment: region " +
                                 std::to_string(region + 1) +
                                 " needs at least three nucleotides");
    }

    std::vector<int> old_to_new(components.size(), -1);
    Chain chain;
    chain.groups.reserve(order.size());
    chain.c3_o3_atoms.resize(order.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        old_to_new[order[i]] = static_cast<int>(i);
        chain.groups.push_back(std::move(components[order[i]]));
    }
    for (const auto &link : links) {
        const int upstream = old_to_new[link.upstream];
        if (upstream < 0 || upstream + 1 >= static_cast<int>(order.size()) ||
            old_to_new[link.downstream] != upstream + 1) {
            throw std::runtime_error(
                "NucleicFragment: invalid backbone direction in region " +
                std::to_string(region + 1));
        }
        chain.c3_o3_atoms[upstream] = {link.c3, link.o3};
    }
    chain.c3_o3_atoms.back() = FindTerminalEnd(chain.groups.back(), selected);
    for (const auto &end_atoms : chain.c3_o3_atoms) {
        if (end_atoms.c3 < 0 || end_atoms.o3 < 0) {
            throw std::runtime_error(
                "NucleicFragment: cannot identify C3'/O3' in region " +
                std::to_string(region + 1));
        }
    }
    return chain;
}

inline auto BuildNucleicChains(const OpenMM::System &system,
                               const std::vector<std::pair<int, int>> &regions)
    -> std::vector<Chain> {
    return ChainBuilder(system, regions).Build();
}

} // namespace nucleic_detail
