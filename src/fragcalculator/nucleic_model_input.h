#pragma once
#ifndef FRAGCALCULATOR_MODEL_INPUT_H_
#define FRAGCALCULATOR_MODEL_INPUT_H_

// 核酸碎片的模型输入. 不含 libtorch: 只填 MaceInput 的 ptr/z/positions.
// 构造时写好原子序数、实原子序号和帽氢锚点; 每步只覆盖 positions, 含帽氢.
// 帽氢沿 GhostH 的每个 con 方向各放一个, 原子序数固定为 1.

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "fragment/nucleic.h"
#include "inferencer/mace_io.h"

struct ModelCapH {
    int root{0};
    int con{0};
    double length{0.0};
    int local{0}; // 该结构在ModelFrag.atoms里的下标, 实原子之后
};

struct ModelFrag {
    int sign{0}; // CHAIN_MAIN +1, CHAIN_OVERLAP -1
    std::int64_t atom_begin{0};
    std::vector<int> atoms; // 实原子的全局序号
    std::vector<ModelCapH> caps;
};

inline auto Ptr2Vec3(const double *pos, int atom_idx) -> std::array<double, 3> {
    const auto base = 3 * static_cast<std::size_t>(atom_idx);
    return {pos[base], pos[base + 1], pos[base + 2]};
}

inline auto CapHydrogenCoordinate(const double *pos, const ModelCapH &cap)
    -> std::array<double, 3> {
    const auto main = Ptr2Vec3(pos, cap.root);
    const auto con = Ptr2Vec3(pos, cap.con);
    const double dx = con[0] - main[0];
    const double dy = con[1] - main[1];
    const double dz = con[2] - main[2];
    return Fragment::CapHydrogenPosition(main, con, cap.length);
}

// num_atoms 是前缀长度, 用来核对原子序数数组.
inline auto BuildNucleicModelInput(const NucleicFragment &fragment,
                                   int num_atoms, std::vector<ModelFrag> &mfrags)
    -> MaceInput {
    if (static_cast<int>(fragment.topo.type.size()) < num_atoms) {
        throw std::runtime_error(
            "NucleicCalculator: atomic numbers are shorter than the prefix");
    }

    MaceInput input;
    input.ptr.clear();
    input.z.clear();

    std::size_t nat = 0;
    for (const auto &frag : fragment.frags) {
        nat += frag.atoms.size();
        for (const auto &h : frag.addh) { nat += h.con.size(); }
    }

    input.ptr.reserve(fragment.frags.size() + 1);
    input.z.reserve(nat);
    input.ptr.push_back(0);

    mfrags.clear();
    mfrags.reserve(fragment.frags.size());

    for (const auto &frag : fragment.frags) {
        if (frag.atoms.empty()) {
            throw std::runtime_error("NucleicCalculator: empty fragment");
        }

        ModelFrag mfrag;
        mfrag.sign = frag.type == FragmentType::CHAIN_OVERLAP ? -1 : 1;
        mfrag.atom_begin = input.ptr.back();
        mfrag.atoms = frag.atoms;

        int local = 0;
        for (const int atom : frag.atoms) {
            const int z = fragment.topo.type[static_cast<std::size_t>(atom)];
            input.z.push_back(z);
            ++local;
        }
        for (const auto &h : frag.addh) {
            for (const int con : h.con) {
                mfrag.caps.push_back(ModelCapH{h.root, con, h.blength, local});
                input.z.push_back(1);
                ++local;
            }
        }
        input.ptr.push_back(input.ptr.back() + local);
        mfrags.push_back(std::move(mfrag));
    }

    input.positions.assign(input.ptr.back() * 3, 0.0);
    if (static_cast<std::int64_t>(input.z.size()) != input.ptr.back() ||
        mfrags.size() + 1 != input.ptr.size()) {
        throw std::runtime_error(
            "NucleicCalculator: model input layout is inconsistent");
    }
    return input;
}

// positions 指向 num_atoms 个原子的交错 xyz (nm). 只写 input.positions.
inline auto UpdateNucleicCoordinates(const std::vector<ModelFrag> &mfrags,
                                     MaceInput &input, const double *positions)
    -> void {
    if (!mfrags.empty() && positions == nullptr) {
        throw std::runtime_error("NucleicCalculator: positions are null");
    }
    for (const auto &mfrag : mfrags) {
        double *dst = input.positions.data() + 3 * mfrag.atom_begin;
        for (const int atom : mfrag.atoms) {
            const auto xyz = Ptr2Vec3(positions, atom);
            dst[0] = xyz[0];
            dst[1] = xyz[1];
            dst[2] = xyz[2];
            dst += 3;
        }
        for (const auto &cap : mfrag.caps) {
            const auto h = CapHydrogenCoordinate(positions, cap);
            dst[0] = h[0];
            dst[1] = h[1];
            dst[2] = h[2];
            dst += 3;
        }
    }
}

#endif // FRAGCALCULATOR_MODEL_INPUT_H_
