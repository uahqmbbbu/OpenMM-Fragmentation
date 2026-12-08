#include <cstddef>
#include <iostream>
#include <memory>
#include <string>

#include "CLI11.hpp"
#include "client-run.h"
#include "infer/protein_inferencer.h"

auto main(int argc, char *argv[]) -> int {
    std::string input_file;
    std::string model_prefix;
    std::string device{"cpu"};
    std::string precision{"fp32"};
    int batch_size{64};
    bool no_cuda_graph{false};

    CLI::App app{"MLP client: receive protein fragments and run per-residue "
                 "HotPP inference"};
    app.add_option("-i,--input", input_file,
                   "inp file, the same one passed to main")
        ->required();
    app.add_option("-m,--model-prefix", model_prefix,
                   "model directory holding <NAME>/lammps-infer.pt for "
                   "ACE-NME, ALA, ..., VAL (e.g. models_by_HotPP)")
        ->required();
    app.add_option("--device", device, "torch device: cpu, cuda:0, ...");
    app.add_option("--precision", precision, "model dtype: fp32 or fp64");
    app.add_option("--batch", batch_size,
                   "fragments of one residue type per forward");
    app.add_flag("--no-cuda-graph", no_cuda_graph,
                 "on CUDA, call the models chunk by chunk instead of "
                 "replaying one CUDA graph per step");
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError &e) { return app.exit(e); }

    return client_run::Run(
        input_file,
        [&] {
            return std::make_unique<ProteinInferencer>(
                model_prefix, device, precision, batch_size, !no_cuda_graph);
        },
        [&](const ProteinInferencer &inferencer) {
            std::cout << "protein models " << model_prefix << ", r_max "
                      << inferencer.r_max << " A, " << precision << ", batch "
                      << batch_size << ", device " << device << std::endl;
            std::cout << "fragments per model:";
            for (std::size_t kind = 0; kind < kAminoCount; ++kind) {
                const auto count = inferencer.KindCounts()[kind];
                if (count > 0) {
                    std::cout << ' ' << AminoName(static_cast<Amino>(kind))
                              << ' ' << count;
                }
            }
            std::cout << std::endl;
            std::cout << "inference path: " << inferencer.PathNote()
                      << std::endl;
        });
}
