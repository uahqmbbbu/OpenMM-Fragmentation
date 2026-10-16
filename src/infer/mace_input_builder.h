#pragma once
#ifndef INFERENCER_MACE_INPUT_H_
#define INFERENCER_MACE_INPUT_H_

// MACE 系模型的输入构建: 一个碎片一个结构, 实原子按碎片顺序, 帽氢跟在
// 本碎片实原子之后. net_charge 取碎片内实原子的电荷之和.

#include <cstdint>
#include <stdexcept>
#include <utility>

#include "infer/input_builder.h"

class MaceInputBuilder : public ModelInputBuilder {
  public:
    auto Build(const Fragment &fragment, int num_atoms) -> void override {
        if (static_cast<int>(fragment.topo.type.size()) < num_atoms) {
            throw std::runtime_error(
                "MaceInputBuilder: atomic numbers are shorter than the prefix");
        }

        input.ptr.clear();
        input.z.clear();
        input.net_charge.clear();

        std::size_t nat = 0;
        for (const auto &frag : fragment.frags) {
            nat += frag.atoms.size();
            for (const auto &h : frag.addh) { nat += h.con.size(); }
        }

        input.ptr.reserve(fragment.frags.size() + 1);
        input.z.reserve(nat);
        input.net_charge.reserve(fragment.frags.size());
        input.ptr.push_back(0);

        mfrags.clear();
        mfrags.reserve(fragment.frags.size());

        for (const auto &frag : fragment.frags) {
            if (frag.atoms.empty()) {
                throw std::runtime_error("MaceInputBuilder: empty fragment");
            }

            ModelFrag mfrag;
            mfrag.sign = frag.type == FragmentType::CHAIN_OVERLAP ? -1 : 1;
            mfrag.atom_begin = input.ptr.back();
            mfrag.atoms = frag.atoms;

            double charge = 0.0;
            int local = 0;
            for (const int atom : frag.atoms) {
                input.z.push_back(fragment.topo.type[static_cast<std::size_t>(atom)]);
                charge += fragment.topo.charge[static_cast<std::size_t>(atom)];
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
            input.net_charge.push_back(charge);
            mfrags.push_back(std::move(mfrag));
        }

        input.positions.assign(input.ptr.back() * 3, 0.0);
        if (static_cast<std::int64_t>(input.z.size()) != input.ptr.back() ||
            mfrags.size() + 1 != input.ptr.size()) {
            throw std::runtime_error(
                "MaceInputBuilder: model input layout is inconsistent");
        }
    }
};

#endif // INFERENCER_MACE_INPUT_H_
