#pragma once

#include <memory>
#include <string>

#include "infer/infer.h"

// 推理器自行管理 Kokkos 运行时：构造时按需初始化，析构时 finalize
auto MakeSymmetrixInferencer(const std::string &model_path,
                             const std::string &jit_artifact,
                             const std::string &device,
                             const std::string &precision,
                             const std::string &execution_profile,
                             const std::string &head, int batch_size)
    -> std::unique_ptr<Inferencer>;
