#pragma once

#include "infer/io_model.h"

class Inferencer {
  public:
    virtual ~Inferencer() = default;

    virtual auto Prepare(const ModelInput &input) -> void = 0;
    [[nodiscard]] virtual auto Forward(const ModelInput &input)
        -> ModelOutput = 0;

    double r_max{0.0};
};
