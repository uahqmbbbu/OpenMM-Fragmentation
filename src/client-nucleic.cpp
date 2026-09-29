#include <iostream>
#include <stdexcept>
#include <string>

#include <torch/script.h>

#include "CLI11.hpp"
#include "clients/client.h"
#include "entrance/topo_serialize.h"
#include "ipc/shm_channel.h"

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
