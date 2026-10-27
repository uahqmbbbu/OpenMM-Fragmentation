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
    std::vector<int> atoms;
    std::vector<GhostH> addh;
};
