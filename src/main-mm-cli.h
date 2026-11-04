#pragma once

#include <cstdlib>
#include <string>

#include "CLI11.hpp"

struct MmCliOptions {
    bool sp{false};
    bool md{false};
    std::string platform_name{"Reference"};
    int threads{4};
    int cuda_device{-1};

    std::string input_file;
    std::string system_file;
    std::string state_file;
    std::string integrator_file;
    std::string traj_file;
    std::string restart_file{"restart.xml"};
};

inline auto ParseMMCLI(int argc, char *argv[]) -> MmCliOptions {
    MmCliOptions opt;
    CLI::App app{"Run an unmodified OpenMM force field simulation"};

    auto mode_group =
        app.add_option_group("Running mode: single point & dynamics");
    mode_group->add_flag("--sp", opt.sp, "Single point");
    mode_group->add_flag("--md", opt.md, "Molecular dynamics");
    mode_group->require_option(1);

    app.add_option("-p,--platform", opt.platform_name, "OpenMM platform")
        ->capture_default_str();
    app.add_option("-j,--threads", opt.threads, "CPU thread count")
        ->capture_default_str();
    app.add_option("--cuda", opt.cuda_device, "CUDA device index")
        ->capture_default_str();

    app.add_option("-i,--input", opt.input_file, "Input option file")
        ->required();
    app.add_option("-s,--system", opt.system_file, "System XML file")
        ->required();
    app.add_option("--state", opt.state_file, "State or restart XML file")
        ->required();
    app.add_option("--integrator", opt.integrator_file,
                   "Integrator XML file")
        ->required();
    app.add_option("-t,--traj", opt.traj_file,
                   "Trajectory file (.dcd, .xyz or .extxyz)")
        ->required();
    app.add_option("-r,--restart", opt.restart_file,
                   "Restart State XML, rewritten every MD interval")
        ->capture_default_str();

    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError &e) { std::exit(app.exit(e)); }

    return opt;
}
