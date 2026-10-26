#pragma once

#include <array>
#include <cstdlib>
#include <string>

#include "CLI11.hpp"

struct CliOptions {
    std::array<std::string, 2> platform_names{"Reference", "Reference"};
    std::array<int, 2> threads{4, 4};
    std::array<int, 2> cuda_device{-1, -1};

    std::string input_file;
    std::array<std::string, 2> system_files;
    std::string state_file;
    std::string integrator_file;
};

inline auto ParseCLI(int argc, char *argv[]) -> CliOptions {
    CliOptions opt;
    CLI::App app{"Prepare full and solute OpenMM contexts"};

    app.add_option("-p,--platforms", opt.platform_names,
                   "Platforms for full and solute systems")
        ->capture_default_str();
    app.add_option("-j,--threads", opt.threads,
                   "CPU thread counts for full and solute systems")
        ->capture_default_str();
    app.add_option("--cuda", opt.cuda_device,
                   "CUDA device indices for full and solute systems")
        ->capture_default_str();

    app.add_option("-i,--input", opt.input_file, "Input option file")
        ->required();
    app.add_option("-s,--system", opt.system_files,
                   "Full and solute System XML files, in that order")
        ->required();
    app.add_option("--state", opt.state_file, "Full State or restart XML file")
        ->required();
    app.add_option("--integrator", opt.integrator_file,
                   "Shared Integrator XML file")
        ->required();

    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError &e) { std::exit(app.exit(e)); }

    return opt;
}
