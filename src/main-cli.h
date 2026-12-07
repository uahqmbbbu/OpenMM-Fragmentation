#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "CLI11.hpp"

struct CliOptions {
    bool sp{false};
    bool md{false};
    bool no_mlp{false};
    bool no_long_range{false};
    std::array<std::string, 2> platform_names{"Reference", "Reference"};
    std::array<int, 2> threads{4, 4};
    std::array<int, 2> cuda_device{-1, -1};

    std::string input_file;
    std::array<std::string, 2> system_files;
    std::string solute_system;
    std::string state_file;
    std::string integrator_file;
    std::string traj_file;
    std::string restart_file{"restart.xml"};
    // 多帧单点：每行一个 State XML，按 force group 输出能量
    std::string frames_file;
    std::string energies_file{"energies.txt"};
    // 多帧单点时另存各 force group 的力（二进制），为空则不输出
    std::string forces_file;
    // 蛋白入口的残基信息文件（prepare_system.py --residue-info）
    std::string residue_info;
};

// 分块方式：蛋白入口另需残基信息文件
enum class SoluteKind : std::uint8_t { Nucleic, Protein };

inline auto ParseCLI(int argc, char *argv[], SoluteKind kind) -> CliOptions {
    CliOptions opt;
    CLI::App app{"Run full and solute OpenMM contexts"};

    auto mode_group =
        app.add_option_group("Running mode: single point & dynamics");
    auto *sp_flag = mode_group->add_flag("--sp", opt.sp, "Single point");
    mode_group->add_flag("--md", opt.md, "Molecular dynamics");
    mode_group->require_option(1);
    app.add_flag("--no-mlp", opt.no_mlp,
                 "Disable ModMLP and the shared-memory client");
    app.add_flag("--no-long-range", opt.no_long_range,
                 "Disable ModNonbonded/ModAmoeba long-range correction");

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
    // Amber 入口的 ModNonbonded 长程项需要；AMOEBA 入口的长程项取自溶质
    // System，不接受此选项
    app.add_option("--solute-system", opt.solute_system,
                   "Long-range System XML for ModNonbonded (Amber entries)");
    if (kind == SoluteKind::Protein) {
        app.add_option("--residue-info", opt.residue_info,
                       "Residue info of the solute System, one line per atom "
                       "(prepare_system.py --residue-info)")
            ->required();
    }
    app.add_option("--state", opt.state_file, "Full State or restart XML file")
        ->required();
    app.add_option("--integrator", opt.integrator_file,
                   "Shared Integrator XML file")
        ->required();
    // --frames 模式不写轨迹，-t 只在其它模式下必需（解析后检查）
    app.add_option("-t,--traj", opt.traj_file,
                   "Trajectory file (.dcd, .xyz or .extxyz)");
    app.add_option("-r,--restart", opt.restart_file,
                   "Restart State XML, rewritten every MD interval")
        ->capture_default_str();
    auto *frames_opt = app.add_option(
        "--frames", opt.frames_file,
        "Text file listing one State XML per line; with --sp, evaluate every "
        "frame in one Context and write per-force-group energies");
    frames_opt->needs(sp_flag);
    app.add_option("-e,--energies", opt.energies_file,
                   "Per-frame energy table written by --frames (Eh)")
        ->capture_default_str()
        ->needs(frames_opt);
    app.add_option("-f,--forces", opt.forces_file,
                   "Per-frame per-force-group forces written by --frames "
                   "(raw float64, Eh/Angstrom; layout in the energy table "
                   "header)")
        ->needs(frames_opt);

    try {
        app.parse(argc, argv);
        if (opt.traj_file.empty() && opt.frames_file.empty()) {
            throw CLI::RequiredError("-t,--traj");
        }
    } catch (const CLI::ParseError &e) { std::exit(app.exit(e)); }

    return opt;
}
