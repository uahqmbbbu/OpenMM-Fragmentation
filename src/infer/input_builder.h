#pragma once
#ifndef INFERENCER_INPUT_BUILDER_H_
#define INFERENCER_INPUT_BUILDER_H_

// 模型输入构建基类. 只与模型有关, 吃通用 Fragment: 按自己的规则把碎片
// 翻译成 ModelInput, 构造时写好组成 (ptr/z/net_charge) 与帽氢锚点,
// 之后每步只调 Update 覆盖 positions (含帽氢).
// 帽氢沿 GhostH 的每个 con 方向各放一个, 原子序数固定为 1.

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "fragment/basic.h"
#include "infer/io_model.h"
#include "util.h"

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

inline auto CapHydrogenCoordinate(const double *pos, const ModelCapH &cap)
    -> std::array<double, 3> {
    const auto main = Ptr2Vec3(pos, cap.root);
    const auto con = Ptr2Vec3(pos, cap.con);
    return Fragment::CapHydrogenPosition(main, con, cap.length);
}

class ModelInputBuilder {
  public:
    virtual ~ModelInputBuilder() = default;

    // num_atoms 是前缀长度, 用来核对原子序数数组.
    virtual auto Build(const Fragment &fragment, int num_atoms) -> void = 0;

    // positions 指向 num_atoms 个原子的交错 xyz (nm). 只写 input.positions.
    auto Update(const double *positions) -> void {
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

    ModelInput input;
    std::vector<ModelFrag> mfrags;
};

#endif // INFERENCER_INPUT_BUILDER_H_
