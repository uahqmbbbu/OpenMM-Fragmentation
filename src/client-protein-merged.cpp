#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>

#include "CLI11.hpp"
#include "client-run.h"
#include "infer/merged_protein_inferencer.h"
#include "infer/protein_common.h"

// 每块边数上限的默认值：3080 上实测较快且显存可控的取值。fp64 的中间量大一倍，
// 取小一些
constexpr std::int64_t kDefaultMaxEdgesFp32 = 20000;
constexpr std::int64_t kDefaultMaxEdgesFp64 = 5000;

auto main(int argc, char *argv[]) -> int {
    std::string input_file;
    std::string model_prefix;
    std::string merged_path;
    std::string device{"cpu"};
    std::string precision{"fp32"};
    int tile_size{64};
    std::int64_t max_edges{-1};
    bool no_cuda_graph{false};

    CLI::App app{"MLP client: receive protein fragments and run the HotPP "
                 "models of all residue types merged into one network"};
    app.add_option("-i,--input", input_file,
                   "inp file, the same one passed to main")
        ->required();
    app.add_option("-m,--model-prefix", model_prefix,
                   "directory of the original models (<NAME>/lammps-infer.pt), "
                   "checked against the merged network")
        ->required();
    app.add_option("--merged", merged_path,
                   "merged network exported by script/hotpp_merge.py export "
                   "<models> --merged <file>")
        ->required();
    app.add_option("--device", device, "torch device: cpu, cuda:0, ...");
    app.add_option("--precision", precision, "model dtype: fp32 or fp64");
    app.add_option("--tile", tile_size,
                   "rows packed per matrix multiply in the network");
    app.add_option("--max-edges", max_edges,
                   "edges per block, 0 for one block (default 20000 for fp32, "
                   "5000 for fp64)");
    app.add_flag("--no-cuda-graph", no_cuda_graph,
                 "on CUDA, run the network directly each step instead of "
                 "replaying one CUDA graph");
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError &e) { return app.exit(e); }

    return client_run::Run(
        input_file,
        [&] {
            if (max_edges < 0) {
                max_edges = protein_infer::ParsePrecision(
                                precision, "client-protein-merged") ==
                                    c10::ScalarType::Double
                                ? kDefaultMaxEdgesFp64
                                : kDefaultMaxEdgesFp32;
            }
            return std::make_unique<MergedProteinInferencer>(
                model_prefix, merged_path, device, precision, tile_size,
                max_edges, !no_cuda_graph);
        },
        [&](const MergedProteinInferencer &inferencer) {
            std::cout << "merged network " << merged_path << " (models "
                      << model_prefix << "), r_max " << inferencer.r_max
                      << " A, " << precision << ", device " << device
                      << std::endl;
            std::cout << "fragments per kind:";
            for (std::size_t kind = 0; kind < kAminoCount; ++kind) {
                const auto count = inferencer.KindCounts()[kind];
                if (count > 0) {
                    std::cout << ' ' << AminoName(static_cast<Amino>(kind))
                              << ' ' << count;
                }
            }
            std::cout << std::endl;
            std::cout << "inference: " << inferencer.PathNote() << std::endl;
        });
}
