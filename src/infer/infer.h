#pragma once
#ifndef INFERENCER_INFERENCER_H_
#define INFERENCER_INFERENCER_H_

// 推理服务基类与模型种类分派. 组成 (ptr, z, net_charge) 全程不变,
// 每步只有坐标变: Prepare 按输入建缓存与缓冲, Forward 只接受组成相同
// 的输入, 只覆盖坐标. 工厂按 ModelKind 产具体的 inferencer 与输入构建器,
// 两者必须配套.

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

#include "infer/input_builder.h"

class Inferencer {
  public:
    virtual ~Inferencer() = default;

    // 正式循环前调用一次: 按 input 的组成建缓存与缓冲. 重复调用推倒重建.
    virtual auto Prepare(const ModelInput &input) -> void = 0;

    // input 的组成必须与 Prepare 时一致, 只允许 positions 变化.
    [[nodiscard]] virtual auto Forward(const ModelInput &input)
        -> ModelOutput = 0;

    double r_max{0.0}; // Å, 来自模型属性
};

enum class ModelKind { MACE, MACE_LES };

inline auto ParseModelKind(const std::string &name) -> ModelKind {
    std::string key = name;

    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });

    if (key == "mace") { return ModelKind::MACE; }
    if (key == "mace-les" || key == "mace_les" || key == "maceles") {
        return ModelKind::MACE_LES;
    }

    throw std::runtime_error("unknown model kind: " + name);
}

// 具体实现在各自的头里, 放在本文件末尾包含, 免得循环依赖.
#include "infer/mace_infer.h"
#include "infer/mace_input_builder.h"

inline auto MakeInferencer(ModelKind kind, const std::string &model_path,
                           const std::string &device,
                           const std::string &precision, int batch_size)
    -> std::unique_ptr<Inferencer> {
    switch (kind) {
    case ModelKind::MACE:
        return std::make_unique<MaceInferencer>(model_path, device, precision,
                                                batch_size);
    case ModelKind::MACE_LES:
        throw std::runtime_error("MACE-LES inferencer is not implemented yet");
    }
    throw std::runtime_error("unreachable model kind");
}

inline auto MakeInputBuilder(ModelKind kind)
    -> std::unique_ptr<ModelInputBuilder> {
    switch (kind) {
    case ModelKind::MACE:
        return std::make_unique<MaceInputBuilder>();
    case ModelKind::MACE_LES:
        throw std::runtime_error(
            "MACE-LES input builder is not implemented yet");
    }
    throw std::runtime_error("unreachable model kind");
}

#endif // INFERENCER_INFERENCER_H_
