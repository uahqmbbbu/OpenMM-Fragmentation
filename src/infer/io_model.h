#pragma once

#include <cstdint>
#include <vector>

struct ModelInput {
    std::vector<std::int64_t> ptr;
    // 各片段的类别（FragUnit::kind），按类别选模型的推理后端使用
    std::vector<int> kind;
    std::vector<int> z;
    std::vector<double> positions;
};

struct ModelOutput {
    std::vector<double> energy;
    std::vector<double> forces;
};
