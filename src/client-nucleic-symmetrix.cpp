#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "CLI11.hpp"
#include "fragment/serialize.h"
#include "infer/input_builder.h"
#include "infer/symmetrix_inferencer.h"
#include "inp.h"
#include "ipc/shm_channel.h"

auto main(int argc, char *argv[]) -> int {
    // The current A1 cuBLAS batched path segfaults with CUDA 12.2; retain the
    // native TeamGEMM implementation unless the caller explicitly overrides it.
    ::setenv("SYMMETRIX_A1_CUBLAS", "0", 0);
    std::string input_file;
    std::string model_path;
    std::string jit_artifact;
    std::string model_kind{"mace"};
    std::string device{"cuda:0"};
    std::string precision{"fp32"};
    std::string execution_profile{"capacity"};
    std::string head;
    int batch_size{8};

    CLI::App app{"MLP client: receive fragments and run Symmetrix inference"};
    app.add_option("-i,--input", input_file,
                   "inp file, the same one passed to main-nucleic")
        ->required();
    app.add_option("-m,--model", model_path, "Symmetrix compact JSON model")
        ->required();
    app.add_option(
        "--jit-artifact", jit_artifact,
        "CUDA JIT artifact; defaults to SYMMETRIX_JIT_DEVICE_ARTIFACT");
    app.add_option("--model-kind", model_kind, "model kind: mace");
    app.add_option("--device", device, "CUDA device: cuda, cuda:0, ...");
    app.add_option("--precision", precision, "model dtype: fp32 or fp64");
    app.add_option("--execution-profile", execution_profile,
                   "execution profile: capacity or speed");
    app.add_option("--head", head, "optional model prediction head");
    app.add_option("--batch", batch_size, "structures per forward");
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError &e) { return app.exit(e); }

    if (model_kind != "mace") {
        std::cerr << "Symmetrix client only supports model-kind mace\n";
        return 1;
    }
    if (jit_artifact.empty()) {
        const char *environment = std::getenv("SYMMETRIX_JIT_DEVICE_ARTIFACT");
        if (environment != nullptr) { jit_artifact = environment; }
    }
    if (jit_artifact.empty()) {
        std::cerr
            << "--jit-artifact or SYMMETRIX_JIT_DEVICE_ARTIFACT is required\n";
        return 1;
    }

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
        SymmetrixKokkosSession session;
        auto inferencer =
            MakeSymmetrixInferencer(model_path, jit_artifact, device, precision,
                                    execution_profile, head, batch_size);
        inferencer->Prepare(builder.input);
        ch->MarkReady();

        std::cout << "MLP client attached: /dev/shm" << ch->name << " ("
                  << ch->header->num_atoms << " atoms, " << frags.size()
                  << " fragments, " << builder.input.z.size() << " model atoms)"
                  << std::endl;
        std::cout << "model " << model_kind << ", r_max " << inferencer->r_max
                  << " A, " << precision << ", batch " << batch_size << ", device "
                  << device << ", backend symmetrix" << std::endl;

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
                const ModelOutput output = inferencer->Forward(builder.input);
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
