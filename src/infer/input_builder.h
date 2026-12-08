#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fragment/types.h"
#include "infer/io_model.h"

struct ModelCapH {
    int root;
    int con;
    double length;
    int local;
};

struct ModelFrag {
    int sign;
    bool chain; // 链片段：真实原子经共价键相连，Update 检查其连通性
    std::int64_t atom_begin;
    std::vector<int> atoms;
    std::vector<ModelCapH> caps;
};

class ModelInputBuilder {
  public:
    auto Build(const std::vector<FragUnit> &frags,
               const std::vector<int> &atomic_numbers) -> void;
    auto Update(const double *positions) -> void;

    ModelInput input;
    std::vector<ModelFrag> mfrags;
    std::size_t num_atoms{0};
};

auto CombineFragmentOutput(const ModelInputBuilder &builder,
                           const ModelOutput &output, const double *positions,
                           bool want_forces, double *forces) -> double;
