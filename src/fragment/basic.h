#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include <openmm/System.h>

enum class FragmentType : std::uint8_t {
    CHAIN_MAIN,
    CHAIN_OVERLAP,
    TWO_BODY,
    THREE_BODY
};

struct GhostH {
    int root;
    std::vector<int> con;
    double blength;
};

struct FragUnit {
    FragmentType type;
    int region;
    std::vector<int> atoms;
    std::vector<GhostH> addh;
};

class Fragment {
  public:
    Fragment(const OpenMM::System &system,
             std::vector<std::pair<int, int>> regions)
        : system(system), regions(std::move(regions)) {}
    virtual ~Fragment() = default;

    auto Initialize() -> void {
        group2atom.clear();
        frags.clear();
        PreFrag();
    }

    virtual auto PreFrag() -> void = 0;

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

[[nodiscard]] inline auto IsOxygen(const OpenMM::System &system, int atom)
    -> bool {
    return IsElement(system, atom, 14.5, 18.5);
}

[[nodiscard]] inline auto IsPhosphorus(const OpenMM::System &system, int atom)
    -> bool {
    return IsElement(system, atom, 28.0, 33.0);
}

[[nodiscard]] inline auto IsHeavyAtom(const OpenMM::System &system, int atom)
    -> bool {
    return system.getParticleMass(atom) > 3.5;
}
