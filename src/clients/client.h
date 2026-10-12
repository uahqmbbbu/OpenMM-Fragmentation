#pragma once
#ifndef CLIENT_H_
#define CLIENT_H_

#include <string>

#include "topology/topology.h"

#include <torch/script.h>

// 每步计算: 输入全体系坐标/盒子, 输出能量 (kJ/mol), 力增量写进 forces
// (kJ/mol/nm)。分片/模型输入构建/力修正组装都挂在这里。
class MlpRunner {
  public:
    MlpRunner(const Topology &topo, const std::string &model_path,
              const std::string &device)
        : topo_(topo) {
        if (!model_path.empty()) {
            model_ = torch::jit::load(model_path, torch::Device(device));
            model_.eval();
            has_model_ = true;
        }
    }

    auto Compute(const double *positions, const double *box9, bool want_energy,
                 bool want_forces, double *forces) -> double {
        const std::size_t n3 = 3 * static_cast<std::size_t>(topo_.n);
        if (want_forces) { std::fill(forces, forces + n3, 0.0); }
        // TODO: 按 topo_.res_idx 分片 -> 构建模型输入 -> model_.forward
        //       -> 力修正与全体系组装。无模型时为调通模式: 贡献全 0。
        (void)positions;
        (void)box9;
        (void)want_energy;
        (void)has_model_;
        return 0.0;
    }

  private:
    const Topology &topo_;
    torch::jit::script::Module model_;
    bool has_model_{false};
};

#endif
