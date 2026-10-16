#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>

#include "entrance/inp.h"
#include "ipc/shm_client.h"
#include "nonbonded/matrix.h"
#include "topology/topo_serialize.h"

#include "calculator/nucleic_calc.h"
#include "fragment/nucleic.h"

#include "CLI11.hpp"

auto main(int argc, char *argv[]) -> int {
    std::string channel_name{"mlp0"};
    std::string input_file;
    std::string model_path;
    std::string model_kind{"mace"};
    std::string device{"cpu"};
    std::string precision{"fp32"};
    int batch_size{8};

    CLI::App app{"MLP client: attach to the OpenMM shm channel and run "
                 "fragment inference"};
    app.add_option("-i,--input", input_file,
                   "inp file, the same one passed to main-nucleic")
        ->required();
    app.add_option("-c,--channel", channel_name,
                   "shm channel name (inp 'shm', default mlp0)");
    app.add_option("-m,--model", model_path, "TorchScript model")->required();
    app.add_option("--model-kind", model_kind, "model kind: mace or mace-les");
    app.add_option("--device", device, "torch device: cpu, cuda:0, ...");
    app.add_option("--precision", precision, "model dtype: fp32 or fp64");
    app.add_option("--batch", batch_size,
                   "structures per forward (neighbor matrix is per batch)");
    app.parse(argc, argv);

    // 建立通道
    MLPipc::ClientChannel ch = MLPipc::ClientAttach(channel_name);

    // 获取Topology
    if (ch.topo == nullptr) {
        throw std::runtime_error("MLP client: channel has no topo");
    }
    const Topology topo = TopoDeserialize(ch.topo, ch.header->topo_size);
    // topo.n 是全体系; 通道原子数只等于前缀 necessary_n
    if (topo.necessary_n <= 0 || topo.necessary_n > topo.n ||
        static_cast<MLPipc::u32>(topo.necessary_n) != ch.header->num_atoms) {
        throw std::runtime_error(
            "MLP client: necessary_n does not match channel atom count");
    }

    // 获取非键设定
    const InpOptions inp = ParseInpFile(input_file);
    const std::string nonbonded_name =
        ToLower(inp.GetOne("nonbonded", "nocutoff"));
    const auto method = nonbonded::ParseNonbondedMethod(nonbonded_name);
    const double cutoff = inp.GetDouble("cutoff", 0);
    if (method != nonbonded::NonbondedMethod::NoCutoff && cutoff < 0.00001) {
        throw std::runtime_error(
            "MLP client: cutoff is required when nonbonded = " +
            nonbonded_name);
    }

    // 得到非键参数
    const auto nonbonded_mat = nonbonded::BuildNonbondedMatrix(topo);

    // 获取regions
    const int num_residues =
        topo.res_idx.empty()
            ? 0
            : *std::max_element(topo.res_idx.begin(), topo.res_idx.end()) + 1;
    auto regions = ParseRegions(inp, num_residues);

    // 通过 Topology 与 regions 构建 Fragment。
    NucleicFragment fragment(topo, regions);
    fragment.Initialize();

    const ModelKind kind = ParseModelKind(model_kind);
    NucleicCalculator calc(fragment, nonbonded_mat, method, cutoff, kind,
                           model_path, device, precision, batch_size);

    // 所有准备工作完毕，标记预备
    ch.MarkReady();

    std::cout << "MLP client attached: /dev/shm" << ch.name << " ("
              << fragment.topo.necessary_n << "/" << fragment.topo.n
              << " atoms, " << fragment.regions.size() << " regions, "
              << fragment.frags.size() << " fragments, " << calc.deduct_pairs()
              << " deduct pairs, " << calc.model_atoms() << " model atoms)"
              << std::endl;
    std::cout << "model " << model_kind << ", r_max " << calc.r_max() << " A, "
              << precision << ", batch " << batch_size << ", device " << device
              << ", nonbonded " << nonbonded_name << ", cutoff " << cutoff
              << " nm" << std::endl;

    while (MLPipc::ClientStep(ch, [&calc](MLPipc::ClientChannel &ch) {
        const bool want_energy = (*ch.flags & MLPipc::kFlagEnergy) != 0;
        const bool want_forces = (*ch.flags & MLPipc::kFlagForces) != 0;

        // positions 与 forces 共用 ch.data; Compute 先读完坐标再写
        // energy/forces
        calc.Compute(ch.data, ch.box, want_energy, want_forces, ch.energy,
                     ch.data);
    })) {}

    std::cout << "MLP client: server shutdown, exit." << std::endl;
    return 0;
}
