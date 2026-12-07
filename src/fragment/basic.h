#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fragment/types.h"

#include <openmm/CustomBondForce.h>
#include <openmm/HarmonicBondForce.h>
#include <openmm/System.h>

class Fragment {
  public:
    Fragment(const OpenMM::System &system,
             const std::vector<std::pair<int, int>> &regions)
        : system(system), regions(regions) {}
    virtual ~Fragment() = default;

    auto Initialize() -> void {
        group2atom.clear();
        frags.clear();
        PreFrag();
        BuildNonbondedPairs();
    }

    virtual auto PreFrag() -> void = 0;

    // 报错信息的前缀
    [[nodiscard]] virtual auto Name() const -> std::string = 0;

    // 各片段原子对按符号累加覆盖次数：正确的分块中每对只能被覆盖 0 或 1
    // 次。覆盖 1 次的原子对已由模型计入，其余原子对交给经典力场。
    auto BuildNonbondedPairs() -> void {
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
                throw std::runtime_error(Name() +
                                         ": invalid interaction pair " +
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

    [[nodiscard]] static auto
    CapHydrogenPosition(const std::array<double, 3> &pos_main,
                        const std::array<double, 3> &pos_con,
                        const double length) -> std::array<double, 3> {
        const double dx = pos_con[0] - pos_main[0];
        const double dy = pos_con[1] - pos_main[1];
        const double dz = pos_con[2] - pos_main[2];
        const double scale = length / std::sqrt(dx * dx + dy * dy + dz * dz);
        return {pos_main[0] + dx * scale, pos_main[1] + dy * scale,
                pos_main[2] + dz * scale};
    }

    auto AppendGroup(FragUnit &unit, const int group) -> void {
        const auto &atoms = group2atom[group];
        unit.atoms.insert(unit.atoms.end(), atoms.begin(), atoms.end());
    }

    const OpenMM::System &system;
    std::vector<std::pair<int, int>> regions;
    std::vector<std::vector<int>> group2atom;
    std::vector<FragUnit> frags;
    std::vector<int> nb_i;
    std::vector<int> nb_j;
};

[[nodiscard]] inline auto IsElement(const OpenMM::System &system, int atom,
                                    double min_mass, double max_mass) -> bool {
    const double mass = system.getParticleMass(atom);
    return mass >= min_mass && mass <= max_mass;
}

[[nodiscard]] inline auto IsCarbon(const OpenMM::System &system, int atom)
    -> bool {
    return IsElement(system, atom, 10.0, 13.5);
}

[[nodiscard]] inline auto IsNitrogen(const OpenMM::System &system, int atom)
    -> bool {
    return IsElement(system, atom, 13.5, 14.5);
}

[[nodiscard]] inline auto IsOxygen(const OpenMM::System &system, int atom)
    -> bool {
    return IsElement(system, atom, 14.5, 18.5);
}

[[nodiscard]] inline auto IsPhosphorus(const OpenMM::System &system, int atom)
    -> bool {
    return IsElement(system, atom, 28.0, 33.0);
}

[[nodiscard]] inline auto IsSulfur(const OpenMM::System &system, int atom)
    -> bool {
    return IsElement(system, atom, 31.5, 33.5);
}

[[nodiscard]] inline auto IsHeavyAtom(const OpenMM::System &system, int atom)
    -> bool {
    return system.getParticleMass(atom) > 3.5;
}

// regions 必须恰好覆盖溶质的每个原子一次
inline auto
ValidateRegionsCoverage(const std::string &name, int num_atoms,
                        const std::vector<std::pair<int, int>> &regions)
    -> void {
    std::vector<int> coverage(num_atoms, 0);

    for (std::size_t region = 0; region < regions.size(); ++region) {
        const auto [begin, end] = regions[region];

        if (begin < 0 || end < begin || end >= num_atoms) {
            throw std::runtime_error(name + ": invalid atom region " +
                                     std::to_string(region + 1));
        }
        for (int atom = begin; atom <= end; ++atom) { ++coverage[atom]; }
    }

    for (int atom = 0; atom < num_atoms; ++atom) {
        if (coverage[atom] != 1) {
            throw std::runtime_error(
                name + ": regions must cover every solute atom exactly once");
        }
    }
}

// 共价键图。AMOEBA 的键在 CustomBondForce 中，同一 System 的
// HarmonicBondForce 是 Urey-Bradley（1-3 作用），因此有 CustomBondForce
// 时只取它；Amber 的键在 HarmonicBondForce 中。
inline auto BuildBondGraph(const OpenMM::System &system)
    -> std::vector<std::vector<int>> {
    std::set<std::pair<int, int>> custom_bonds;
    std::set<std::pair<int, int>> harmonic_bonds;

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
    std::vector<std::vector<int>> graph(system.getNumParticles());
    for (const auto &[a, b] : unique_bonds) {
        graph[a].push_back(b);
        graph[b].push_back(a);
    }
    return graph;
}
