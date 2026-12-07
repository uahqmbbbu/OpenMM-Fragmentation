#pragma once

#include <cstdint>
#include <vector>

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
    // 片段类别，决定使用哪个模型：蛋白为中心残基的 Amino 类型（重叠片段为
    // ACE_NME），核酸只有一个模型，恒为 0
    int kind{0};
    std::vector<int> atoms;
    std::vector<GhostH> addh;
};
