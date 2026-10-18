#pragma once

#include <memory>

#include "entrance/build_system.h"
#include "entrance/inp.h"
#include "entrance/xml_read.h"
#include "topology/topo.h"

#include <openmm/Context.h>
#include <openmm/Platform.h>
#include <openmm/State.h>
#include <openmm/System.h>

#include "CLI11.hpp"

extern "C" OPENMM_EXPORT void registerReferenceMLPKernelFactories();

struct CliOptions {
    bool sp{false};
    bool md{false};
    std::string platform_name{"Reference"};
    int threads{4};
    std::string input_file;
    std::vector<std::string> system_files;
    std::string traj_file;
    std::string restart_file{"restart.xml"};
    std::string integrator_xml;
    std::string state_xml;
    std::string system_xml;
    std::string info_file;
};

inline auto ParseCLI(int argc, char *argv[]) -> CliOptions {
    CliOptions opt;

    CLI::App app{""};

    auto mode_group =
        app.add_option_group("Running mode: single point & dynamics");
    mode_group->add_flag("--sp", opt.sp, "single point");
    mode_group->add_flag("--md", opt.md, "molecular dynamics");
    mode_group->require_option(1);

    app.add_option("-p", opt.platform_name, "Running platform");
    app.add_option(
           "-j,--threads", opt.threads,
           "Thread count for the CPU platform, <= 0 means OpenMM default")
        ->capture_default_str();
    app.add_option("-i", opt.input_file, "Input file")->required();
    app.add_option("-s", opt.system_files,
                   "Structure files: one pdb/pdbx/cif, or a parm7 + rst7 pair")
        ->required();
    app.add_option("-t", opt.traj_file, "Trajectory file")->required();
    app.add_option("-r,--restart", opt.restart_file,
                   "Restart state XML, rewritten every interval")
        ->capture_default_str();

    app.add_option("--integ", opt.integrator_xml, "Integrator XML file");
    app.add_option("--state", opt.state_xml, "State XML file");
    app.add_option("--system", opt.system_xml, "System XML file");
    app.add_option("--info", opt.info_file, "System topology info file");

    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError &e) { std::exit(app.exit(e)); }
    return opt;
}

inline auto SetupPlatform(const std::string &platform_name, int threads)
    -> OpenMM::Platform & {
    std::cout << "------- OpenMM Environment Check -------" << std::endl;
    OpenMM::Platform::loadPluginsFromDirectory(
        OpenMM::Platform::getDefaultPluginsDirectory());

    // OpenMM 8.x 之后的 API: 检查所有可用的 Platform
    const int num_platforms = OpenMM::Platform::getNumPlatforms();
    std::cout << "Total Platforms registered in OpenMM core: " << num_platforms
              << "\n";
    for (int i = 0; i < num_platforms; ++i) {
        const std::string name = OpenMM::Platform::getPlatform(i).getName();
        std::cout << "Found Platform: " << name << "\n";
    }
    std::cout << std::flush;

    OpenMM::Platform &platform =
        OpenMM::Platform::getPlatformByName(platform_name);
    if (platform.getName() == "CPU" && threads > 0) {
        platform.setPropertyDefaultValue("Threads", std::to_string(threads));
    }
    registerReferenceMLPKernelFactories();
    std::cout << "Using forced Platform \"" << platform.getName() << "\""
              << std::endl;
    return platform;
}

struct SimulationObjects {
    std::unique_ptr<OpenMM::System> system;
    std::unique_ptr<OpenMM::Integrator> integrator;
    std::unique_ptr<OpenMM::State> init_state;
    Topology topo;
};

// -s 为单个 pdb 时走 inp+力场流程, 为 parm7+rst7 时走 Amber 解析流程;
// --system/--state/--integ 可分别用已有 XML 覆盖生成结果.
inline auto BuildSimulationObjects(const CliOptions &opt, const InpOptions &inp)
    -> SimulationObjects {
    auto is_pdb = [](const std::string &path) {
        const std::string ext = ToLower(path_util::Extension(path));
        return ext == ".pdb" || ext == ".pdbx" || ext == ".cif";
    };
    auto is_parm7 = [](const std::string &path) {
        const std::string ext = ToLower(path_util::Extension(path));
        return ext == ".parm7" || ext == ".prmtop" || ext == ".top" ||
               ext == ".parm";
    };
    auto is_rst7 = [](const std::string &path) {
        const std::string ext = ToLower(path_util::Extension(path));
        return ext == ".rst7" || ext == ".inpcrd" || ext == ".crd" ||
               ext == ".rst";
    };

    // -s 结构来源只需解析一次: 残基归属提取始终需要, 生成流程也以此为输入
    std::string topo_source; // 残基归属提取来源文件 (pdb 或 parm7)
    bool topo_is_amber{false};
    std::string parm7, rst7;
    if (opt.system_files.size() == 1 && is_pdb(opt.system_files[0])) {
        topo_source = opt.system_files[0];
    } else if (opt.system_files.size() == 2) {
        if (is_parm7(opt.system_files[0]) && is_rst7(opt.system_files[1])) {
            parm7 = opt.system_files[0];
            rst7 = opt.system_files[1];
        } else if (is_parm7(opt.system_files[1]) &&
                   is_rst7(opt.system_files[0])) {
            parm7 = opt.system_files[1];
            rst7 = opt.system_files[0];
        } else {
            throw std::runtime_error(
                "ERROR: -s expects one pdb file, or a parm7 + rst7 pair");
        }
        topo_source = parm7;
        topo_is_amber = true;
    } else {
        throw std::runtime_error(
            "ERROR: -s expects one pdb file, or a parm7 + rst7 pair");
    }

    // 任一 XML 缺失时走生成流程, 齐全时直接使用
    BuiltXmls built;
    if (opt.system_xml.empty() || opt.state_xml.empty() ||
        opt.integrator_xml.empty()) {
        auto setup = BuildSetupFromInp(inp);
        setup.platform_name = opt.platform_name;
        if (topo_is_amber) {
            std::cout << "Structure source: Amber " << parm7 << " + " << rst7
                      << std::endl;
            built = BuildXmlsFromAmber(setup, parm7, rst7);
        } else {
            std::cout << "Structure source: PDB " << topo_source << std::endl;
            built = BuildXmlsFromPDB(setup, topo_source);
        }
    } else {
        std::cout << "Using provided system/state/integrator XML files."
                  << std::endl;
    }

    SimulationObjects objects;
    objects.system = opt.system_xml.empty()
                         ? GetSystemFromXMLString(built.system_xml)
                         : GetSystemFromXML(opt.system_xml);
    objects.integrator = opt.integrator_xml.empty()
                             ? GetIntegratorFromXMLString(built.integrator_xml)
                             : GetIntegratorFromXML(opt.integrator_xml);
    objects.init_state = opt.state_xml.empty()
                             ? GetStateFromXMLString(built.state_xml)
                             : GetStateFromXML(opt.state_xml);

    objects.topo =
        topo_is_amber ? TopoFromAmber(topo_source) : TopoFromPDB(topo_source);
    TopoFillNonbonded(objects.topo, *objects.system);
    return objects;
}
