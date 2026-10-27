#pragma once

#include <cstdint>
#include <vector>

struct ModelInput {
    std::vector<std::int64_t> ptr;
    std::vector<int> z;
    std::vector<double> positions;
};

struct ModelOutput {
    std::vector<double> energy;
    std::vector<double> forces;
};
