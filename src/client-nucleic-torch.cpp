#include <iostream>
#include <memory>
#include <string>

#include "CLI11.hpp"
#include "client-run.h"
#include "infer/torch_inferencer.h"

auto main(int argc, char *argv[]) -> int {
    std::string input_file;
    std::string model_path;
    std::string model_kind{"mace"};
    std::string device{"cpu"};
    std::string precision{"fp32"};
    int batch_size{8};

    CLI::App app{"MLP client: receive fragments and run model inference"};
    app.add_option("-i,--input", input_file,
                   "inp file, the same one passed to main-nucleic")
        ->required();
    app.add_option("-m,--model", model_path, "TorchScript model")->required();
    app.add_option("--model-kind", model_kind, "model kind: mace or mace-les");
    app.add_option("--device", device, "torch device: cpu, cuda:0, ...");
    app.add_option("--precision", precision, "model dtype: fp32 or fp64");
    app.add_option("--batch", batch_size, "structures per forward");
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError &e) { return app.exit(e); }

    return client_run::Run(
        input_file,
        [&] {
            return std::make_unique<TorchInferencer>(
                ParseModelKind(model_kind), model_path, device, precision,
                batch_size);
        },
        [&](const TorchInferencer &inferencer) {
            std::cout << "model " << model_kind << ", r_max "
                      << inferencer.r_max << " A, " << precision << ", batch "
                      << batch_size << ", device " << device << std::endl;
        });
}
