#pragma once
#ifndef CLIENT_H_
#define CLIENT_H_

#include <string>

#include "fragment/basic.h"

#include <torch/script.h>

// 每步计算: 输入前缀坐标/盒子, 输出能量 (kJ/mol), 力增量写进 forces
// (kJ/mol/nm)。分片结果在 fragment (调用方已 Initialize),
// 模型输入构建/力修正组装都挂在这里。
// fragment.topo.n 是全体系原子数。坐标和力只含前缀,
// 长度 necessary_n == 通道 num_atoms。
// 契约: forces 可能与 positions 指向同一块共享内存 (通道缓冲区复用),
// 必须把坐标/盒子全部消费完 (拷进 tensor 等) 之后再写 forces。
// fragment 的引用必须覆盖 runner 的整个生命周期。
class MlpRunner {
  public:
    MlpRunner(const Fragment &fragment, const std::string &model_path,
              const std::string &device)
        : fragment_(fragment) {
        if (!model_path.empty()) {
            model_ = torch::jit::load(model_path, torch::Device(device));
            model_.eval();
            has_model_ = true;
        }
    }

    auto Compute(const double *positions, const double *box9, bool want_energy,
                 bool want_forces, double *forces) -> double {
        const std::size_t n3 =
            3 * static_cast<std::size_t>(fragment_.topo.necessary_n);
        // TODO: 按 fragment_.frags 取坐标 -> 构建模型输入 -> model_.forward
        //       -> 力修正后写回这段前缀。无模型时为调通模式: 贡献全 0。
        // 注意先把输入消费完 (拷进 tensor), 最后才写 forces (见上方契约)。
        (void)positions;
        (void)box9;
        (void)want_energy;
        (void)has_model_;
        if (want_forces) { std::fill(forces, forces + n3, 0.0); }
        return 0.0;
    }

  private:
    const Fragment &fragment_;
    torch::jit::script::Module model_;
    bool has_model_{false};
};

#endif
