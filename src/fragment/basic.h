#pragma once
#ifndef FRAGMENT_BASIC_H
#define FRAGMENT_BASIC_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "topology/topology.h"

enum class FragmentType : std::uint8_t {
    CHAIN_MAIN,
    CHAIN_OVERLAP,
    TWO_BODY,
    THREE_BODY
};

// 补氢: 对每个 con 方向各补一个 H,
// 位置 = root + (con - root) / |con - root| * blength
struct GhostH {
    int root;
    std::vector<int> con;
    double blength;
};

struct FragUnit {
    FragmentType type;
    int region;
    std::vector<int> atoms; // 实原子全局索引
    std::vector<GhostH> addh;
};

// 分块方法基类: 构造后调 Initialize 完成预分块, 结果直接读 units
class Fragment {
  public:
    explicit Fragment(const Topology &topo_out,
                      std::vector<std::pair<int, int>> &regions)
        : topo(topo_out), regions(regions) {}
    virtual ~Fragment() = default;

    auto Initialize() -> void;
    virtual auto PreFrag() -> void = 0;
    virtual auto AdjustAtomResidue(int, int &) -> void {}
    virtual auto BuildDeductPairs() -> void = 0;
    // 要扣掉的经典原子对: 分块组合里净计数不为 0 的实原子对.
    // 由子类按自己的分块规则填, 越界与否交给使用方核对.

    [[nodiscard]] auto FindAtomInNames(const int residue,
                                       const std::string &name) const -> int;

    [[nodiscard]] static auto
    CapHydrogenPosition(const std::array<double, 3> &pos_main,
                        const std::array<double, 3> &pos_con,
                        const double length) -> std::array<double, 3>;

    auto AppendResidue(FragUnit &unit, const int residue) -> void;

    Topology topo;
    std::vector<std::pair<int, int>> regions; // 0-based 残基闭区间

    int num_residues = 0;
    std::vector<std::vector<int>> res2atom; // 残基 -> 原子全局索引
    std::vector<FragUnit> frags;
    std::vector<int> deduct_i, deduct_j; // 要扣的原子对, i < j, 全局序号

    static constexpr double OHLength = 0.098; // OP3-H, nm
    static constexpr double CHLength = 0.109; // C3'-H, nm
};

inline auto Fragment::Initialize() -> void {
    num_residues =
        *std::max_element(topo.res_idx.begin(), topo.res_idx.end()) + 1;
    if (regions.empty()) { regions = {{0, num_residues - 1}}; }

    // 按残基分组原子, AdjustAtomResidue 留给子类改写归属 (如核酸 O3')
    res2atom.assign(num_residues, {});
    for (std::size_t i = 0; i < topo.res_idx.size(); ++i) {
        int res = topo.res_idx[i];
        AdjustAtomResidue(static_cast<int>(i), res);
        res2atom[res].emplace_back(static_cast<int>(i));
    }

    PreFrag();
    BuildDeductPairs();
}

inline auto Fragment::FindAtomInNames(const int residue,
                                      const std::string &name) const -> int {
    int idx = -999;

    for (const int atom : res2atom[residue]) {
        if (topo.names[atom] == name) idx = atom;
    }

    if (idx == -999) {
        throw std::runtime_error("Fragment: atom " + std::string(name) +
                                 " not found in residue " +
                                 std::to_string(residue));
    }
    return idx;
}

inline auto Fragment::CapHydrogenPosition(const std::array<double, 3> &pos_main,
                                          const std::array<double, 3> &pos_con,
                                          const double length)
    -> std::array<double, 3> {

    const double dx = pos_con[0] - pos_main[0];
    const double dy = pos_con[1] - pos_main[1];
    const double dz = pos_con[2] - pos_main[2];
    const double scale = length / std::sqrt(dx * dx + dy * dy + dz * dz);
    return {pos_main[0] + dx * scale, pos_main[1] + dy * scale,
            pos_main[2] + dz * scale};
}

inline auto Fragment::AppendResidue(FragUnit &unit, const int residue) -> void {
    const auto &atoms = res2atom[residue];
    unit.atoms.insert(unit.atoms.end(), atoms.begin(), atoms.end());
};
#endif
