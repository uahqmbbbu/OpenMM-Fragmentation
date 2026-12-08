#include <algorithm>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "CLI11.hpp"
#include "fragment/serialize.h"
#include "infer/input_builder.h"
#include "infer/protein_inferencer.h"
#include "inp.h"
#include "ipc/shm_channel.h"

auto main(int argc, char *argv[]) -> int {
    std::string input_file;
    std::string model_prefix;
    std::string device{"cpu"};
    std::string precision{"fp32"};
    int batch_size{64};

    CLI::App app{"MLP client: receive protein fragments and run per-residue "
                 "HotPP inference"};
    app.add_option("-i,--input", input_file,
                   "inp file, the same one passed to main")
        ->required();
    app.add_option("-m,--model-prefix", model_prefix,
                   "model path prefix: <prefix><AMINO>.pt for ACE_NME, ALA, "
                   "..., e.g. models/")
        ->required();
    app.add_option("--device", device, "torch device: cpu, cuda:0, ...");
    app.add_option("--precision", precision, "model dtype: fp32 or fp64");
    app.add_option("--batch", batch_size,
                   "fragments of one residue type per forward");
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError &e) { return app.exit(e); }

    const InpOptions inp = ParseInpFile(input_file);
    const std::string channel_name = inp.GetOne("shm", "mlp0");
    auto ch = MLPipc::client::Attach(channel_name);

    // 此后的错误报告给 main，main 立即报错而不必等满超时
    return MLPipc::client::RunReportingErrors(*ch, [&]() -> int {
        const std::size_t frags_size = ch->header->frags_size.load();
        std::vector<char> frags_blob(frags_size);
        std::memcpy(frags_blob.data(), ch->frags, frags_size);
        const auto frags = frag_ser::Deserialize(frags_blob);

        std::vector<int> atomic_numbers(ch->header->num_atoms);
        const auto *atomic_numbers_data =
            static_cast<const char *>(ch->frags) + frags_size;
        std::memcpy(atomic_numbers.data(), atomic_numbers_data,
                    atomic_numbers.size() * sizeof(int));

        ModelInputBuilder builder;
        builder.Build(frags, atomic_numbers);
        ProteinInferencer inferencer(model_prefix, device, precision, batch_size);
        inferencer.Prepare(builder.input);
        ch->MarkReady();

        std::cout << "MLP client attached: /dev/shm" << ch->name << " ("
                  << ch->header->num_atoms << " atoms, " << frags.size()
                  << " fragments, " << builder.input.z.size() << " model atoms)"
                  << std::endl;
        std::cout << "protein models " << model_prefix << "*.pt, r_max "
                  << inferencer.r_max << " A, " << precision << ", batch "
                  << batch_size << ", device " << device << std::endl;
        std::cout << "fragments per model:";
        for (std::size_t kind = 0; kind < kAminoCount; ++kind) {
            const auto count = inferencer.KindCounts()[kind];
            if (count > 0) {
                std::cout << ' ' << AminoName(static_cast<Amino>(kind)) << ' '
                          << count;
            }
        }
        std::cout << std::endl;

        std::vector<double> positions(3 * atomic_numbers.size());
        bool first_request = true;
        while (MLPipc::client::WaitRequest(*ch)) {
            auto &channel = *ch;
            const bool want_energy =
                (channel.header->flags & MLPipc::kFlagEnergy) != 0;
            const bool want_forces =
                (channel.header->flags & MLPipc::kFlagForces) != 0;
            if (want_energy || want_forces) {
                std::copy_n(channel.data, positions.size(), positions.data());
                builder.Update(positions.data());
                const ModelOutput output = inferencer.Forward(builder.input);
                const double energy = CombineFragmentOutput(
                    builder, output, positions.data(), want_forces, channel.data);
                if (want_energy) { channel.header->energy = energy; }
                if (first_request) {
                    std::cout << "First inference completed";
                    if (want_energy) {
                        std::cout << ", MLP energy " << energy << " kJ/mol";
                    }
                    std::cout << std::endl;
                }
            }
            first_request = false;
            MLPipc::client::Respond(channel);
        }

        std::cout << "MLP client: server shutdown, exit." << std::endl;
        return 0;
    });
}
