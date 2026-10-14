#include <iostream>
#include <stdexcept>
#include <string>

#include <torch/script.h>

#include "CLI11.hpp"
#include "clients/client.h"
#include "fragment/nucleic.h"
#include "ipc/shm_client.h"
#include "topology/topo_serialize.h"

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

    MLPipc::ClientChannel ch = MLPipc::ClientAttach(channel_name);

    if (ch.topo == nullptr) {
        throw std::runtime_error("MLP client: channel has no topo");
    }
    auto decoded = TopoDeserialize(ch.topo, ch.header->topo_size);
    // topo.n 是全体系; 通道原子数只等于前缀 necessary_n
    if (decoded.topo.necessary_n <= 0 ||
        decoded.topo.necessary_n > decoded.topo.n ||
        static_cast<MLPipc::u32>(decoded.topo.necessary_n) !=
            ch.header->num_atoms) {
        throw std::runtime_error(
            "MLP client: necessary_n does not match channel atom count");
    }

    // 通过 Topology 与 regions 构建 Fragment。
    // Fragment自己持有一份内部的Topology和regions
    // Initialize 会改 fragment自己的原子名副本 (O3' -> OP3)
    // 此处完成分块，得到一连串FragUnit
    NucleicFragment fragment(decoded.topo, decoded.regions);
    fragment.Initialize();

    // topo 已消费, 标记预备，准备计算
    ch.MarkReady();

    MlpRunner runner(fragment, model_path, device);
    std::cout << "MLP client attached: /dev/shm" << ch.name << " ("
              << fragment.topo.necessary_n << "/" << fragment.topo.n
              << " atoms, " << fragment.regions.size() << " regions, "
              << fragment.frags.size() << " fragments, "
              << fragment.topo.expair.size() << " exceptions"
              << (model_path.empty() ? ", dry run" : ", model loaded") << ")"
              << std::endl;

    while (MLPipc::ClientStep(ch, [&runner](MLPipc::ClientChannel &ch) {
        const bool want_energy = (*ch.flags & MLPipc::kFlagEnergy) != 0;
        const bool want_forces = (*ch.flags & MLPipc::kFlagForces) != 0;

        // positions 与 forces 共用 ch.data; Compute 契约: 消费完输入再写输出
        *ch.energy =
            runner.Compute(ch.data, ch.box, want_energy, want_forces, ch.data);
    })) {}

    std::cout << "MLP client: server shutdown, exit." << std::endl;
    return 0;
}
