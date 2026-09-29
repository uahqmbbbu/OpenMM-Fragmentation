// MLP client: 与 main-nucleic (OpenMM 侧) 配套的推理进程。
// 只链接 libtorch, 不链接 OpenMM —— 跨进程边界只交换共享内存里的 POD
// 数据, 从根上避开两边 C++ ABI 不一致的问题。
//
// 启动流程: attach 共享内存通道 -> 读 TOPO 块得到体系拓扑
//           -> (可选) 加载 TorchScript 模型 -> 进入乒乓循环。
// 每步: 等 server 写坐标 -> 推理 -> 写回能量与全体系力增量 -> 唤醒 server。
//
// 单位与 server 一致 (OpenMM 原生): nm, kJ/mol, kJ/mol/nm。

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>

#include <torch/script.h>

#include "CLI11.hpp"
#include "entrance/topo_serialize.h"
#include "ipc/shm_channel.h"

namespace {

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

} // namespace

auto main(int argc, char *argv[]) -> int {
    std::string channel_name{"mlp0"};
    std::string model_path;
    std::string device{"cpu"};

    CLI::App app{"MLP client: attach to the OpenMM shm channel and run "
                 "fragment inference"};
    app.add_option("-c,--channel", channel_name,
                   "shm channel name (inp 'shm', default mlp0)");
    app.add_option("-m,--model", model_path,
                   "TorchScript model file (omit for dry run)");
    app.add_option("--device", device, "torch device: cpu, cuda:0, ...");
    app.parse(argc, argv);

    MLPipc::Channel ch = MLPipc::ClientAttach(channel_name);

    const auto [topo_data, topo_size] = MLPipc::TopoBlob(ch);
    if (topo_data == nullptr) {
        throw std::runtime_error("MLP client: channel has no TOPO block");
    }
    const Topology topo = TopoDeserialize(topo_data, topo_size);
    if (topo.n != static_cast<int>(ch.NumAtoms())) {
        throw std::runtime_error("MLP client: topology atom count does not "
                                 "match channel header");
    }

    MlpRunner runner(topo, model_path, device);
    std::cout << "MLP client attached: /dev/shm" << ch.name << " (" << topo.n
              << " atoms, " << topo.expair.size() << " exceptions"
              << (model_path.empty() ? ", dry run" : ", model loaded") << ")"
              << std::endl;

    MLPipc::u32 last = 0;
    while (MLPipc::ClientWaitRequest(ch, last)) {
        const bool want_energy = (ch.header->flags & MLPipc::kFlagEnergy) != 0;
        const bool want_forces = (ch.header->flags & MLPipc::kFlagForces) != 0;
        const double energy =
            runner.Compute(MLPipc::Positions(ch), ch.header->box, want_energy,
                           want_forces, MLPipc::Forces(ch));
        ch.header->energy = energy;
        MLPipc::ClientRespond(ch, last);
    }

    std::cout << "MLP client: server shutdown, exit." << std::endl;
    MLPipc::ClientDetach(ch);
    return 0;
}
