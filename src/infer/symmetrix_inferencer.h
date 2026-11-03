#pragma once

#include <memory>
#include <string>

#include "infer/infer.h"

class SymmetrixKokkosSession {
  public:
    SymmetrixKokkosSession();
    ~SymmetrixKokkosSession();

    SymmetrixKokkosSession(const SymmetrixKokkosSession &) = delete;
    auto operator=(const SymmetrixKokkosSession &)
        -> SymmetrixKokkosSession & = delete;

  private:
    bool owned{false};
};

auto MakeSymmetrixInferencer(const std::string &model_path,
                             const std::string &jit_artifact,
                             const std::string &device,
                             const std::string &precision,
                             const std::string &execution_profile,
                             const std::string &head, int batch_size)
    -> std::unique_ptr<Inferencer>;
