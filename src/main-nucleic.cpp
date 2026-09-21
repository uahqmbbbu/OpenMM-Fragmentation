#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "MLPForce.h"
#include "entrance/build_system.h"
#include "entrance/inp.h"
#include "entrance/topo.h"
#include "entrance/xml_read.h"
#include "modify/remove_force.h"

#include <openmm/Context.h>
#include <openmm/Platform.h>
#include <openmm/State.h>
#include <openmm/System.h>

#include "CLI11.hpp"

extern "C" OPENMM_EXPORT void registerReferenceMLPKernelFactories();

namespace {

struct CliOptions {
    bool sp{false};
    bool md{false};
    std::string platform_name{"Reference"};
    std::string input_file;
    std::vector<std::string> system_files;
    std::string traj_file;
    std::string integrator_xml;
    std::string state_xml;
    std::string system_xml;
    std::string info_file;
};

auto ParseCLI(int argc, char *argv[]) -> CliOptions {
    CliOptions opt;

    CLI::App app{""};

    auto mode_group =
        app.add_option_group("Running mode: single point & dynamics");
    mode_group->add_flag("--sp", opt.sp, "single point");
    mode_group->add_flag("--md", opt.md, "molecular dynamics");
    mode_group->require_option(1);

    app.add_option("-p", opt.platform_name, "Running platform");
    app.add_option("-i", opt.input_file, "Input file")->required();
    app.add_option("-s", opt.system_files,
                   "Structure files: one pdb/pdbx/cif, or a parm7 + rst7 pair")
        ->required();
    app.add_option("-t", opt.traj_file, "Trajectory file")->required();

    app.add_option("--integ", opt.integrator_xml, "Integrator XML file");
    app.add_option("--state", opt.state_xml, "State XML file");
    app.add_option("--system", opt.system_xml, "System XML file");
    app.add_option("--info", opt.info_file, "System topology info file");

    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError &e) { std::exit(app.exit(e)); }
    return opt;
}

auto SetupPlatform(const std::string &platform_name) -> OpenMM::Platform & {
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
    if (platform.getName() == "CPU") {
        platform.setPropertyDefaultValue("Threads", "4");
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
auto BuildSimulationObjects(const CliOptions &opt, const InpOptions &inp)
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

    BuiltXmls built;
    std::string topo_source; // 残基归属提取来源文件 (pdb 或 parm7)
    bool topo_is_amber{false};
    if (!opt.system_xml.empty() && !opt.state_xml.empty() &&
        !opt.integrator_xml.empty()) {
        // 三个 XML 齐全时直接使用, 不再走生成流程
        std::cout << "Using provided system/state/integrator XML files."
                  << std::endl;
        if (opt.system_files.size() == 1 && is_pdb(opt.system_files[0])) {
            topo_source = opt.system_files[0];
        } else if (opt.system_files.size() == 2) {
            if (is_parm7(opt.system_files[0]) && is_rst7(opt.system_files[1])) {
                topo_source = opt.system_files[0];
                topo_is_amber = true;
            } else if (is_parm7(opt.system_files[1]) &&
                       is_rst7(opt.system_files[0])) {
                topo_source = opt.system_files[1];
                topo_is_amber = true;
            }
        }
        if (topo_source.empty()) {
            throw std::runtime_error(
                "ERROR: -s expects one pdb file, or a parm7 + rst7 pair");
        }
    } else {
        auto setup = BuildSetupFromInp(inp);
        setup.platform_name = opt.platform_name;

        if (opt.system_files.size() == 1 && is_pdb(opt.system_files[0])) {
            std::cout << "Structure source: PDB " << opt.system_files[0]
                      << std::endl;
            built = BuildXmlsFromPDB(setup, opt.system_files[0]);
            topo_source = opt.system_files[0];
        } else if (opt.system_files.size() == 2) {
            std::string parm7, rst7;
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
            std::cout << "Structure source: Amber " << parm7 << " + " << rst7
                      << std::endl;
            built = BuildXmlsFromAmber(setup, parm7, rst7);
            topo_source = parm7;
            topo_is_amber = true;
        } else {
            throw std::runtime_error(
                "ERROR: -s expects one pdb file, or a parm7 + rst7 pair");
        }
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

} // namespace

auto main(int argc, char *argv[]) -> int {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    const auto opt = ParseCLI(argc, argv);
    const InpOptions inp = ParseInpFile(opt.input_file);

    std::cout << "------- OpenMM Environment Check -------" << std::endl;
    OpenMM::Platform &platform = SetupPlatform(opt.platform_name);
    std::cout << "\n" << std::flush;

    std::cout << "-------  OpenMM System Built Up  -------" << std::endl;
    auto objects = BuildSimulationObjects(opt, inp);
    const Topology &topo = objects.topo;

    const int num_residues =
        topo.res_idx.empty()
            ? 0
            : *std::max_element(topo.res_idx.begin(), topo.res_idx.end()) + 1;

    std::cout << "Particles: " << objects.system->getNumParticles()
              << ", Forces: " << objects.system->getNumForces() << std::endl;
    std::cout << "Topology: " << topo.n << " atoms, " << num_residues
              << " residues, " << topo.expair.size() << " exceptions"
              << std::endl;

    // 去除重复的力
    const auto regions = ParseRegions(inp, num_residues);
    const auto region_atoms = RegionAtoms(regions, topo);
    RemoveBond(*objects.system, region_atoms);
    RemoveAngle(*objects.system, region_atoms);
    RemoveDihedral(*objects.system, region_atoms);
    std::cout << "Corresponding modification applied." << std::endl;

    // 加载 MLP 通道 Force: 坐标/盒子经共享内存透传给外部 client,
    // 分片/推理/修正全部在 client 侧完成
    const std::string shm_name = inp.GetOne("shm", "mlp0");
    auto *mlp_force = new MLP::MLPForce(shm_name);
    objects.system->addForce(mlp_force);
    std::cout << "MLPForce added to System (shm name: " << shm_name << ")."
              << std::endl;

    OpenMM::Context context(*objects.system, *objects.integrator, platform);
    context.setState(*objects.init_state);
    std::cout << "Initial state applied to context." << std::endl;

    if (opt.sp) {
        const OpenMM::State state = context.getState(OpenMM::State::Energy);
        std::cout << "Potential energy: " << state.getPotentialEnergy()
                  << " kJ/mol" << std::endl;
    }

    return 0;
}
