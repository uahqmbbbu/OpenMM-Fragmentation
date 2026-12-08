#include <cstdlib>
#include <iostream>
#include <string>

#include "CLI11.hpp"
#include "client-run.h"
#include "infer/symmetrix_inferencer.h"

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

    return client_run::Run(
        input_file,
        [&] {
            return MakeSymmetrixInferencer(model_path, jit_artifact, device,
                                           precision, execution_profile, head,
                                           batch_size);
        },
        [&](const Inferencer &inferencer) {
            std::cout << "model " << model_kind << ", r_max "
                      << inferencer.r_max << " A, " << precision << ", batch "
                      << batch_size << ", device " << device
                      << ", backend symmetrix" << std::endl;
        });
}
