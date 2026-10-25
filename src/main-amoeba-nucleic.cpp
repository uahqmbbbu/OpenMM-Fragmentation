// main-nucleic 的 AMOEBA (TinkerFiles) 版本.
// 差异: -s 接受 topo.pdb + tinker xyz + prm/key (见 enter_amoeba.h);
// 区域置零与力组分配走 AMOEBA 专用实现.
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "enter_amoeba.h"
#include "md/md.h"
#include "md/md_amoeba.h"
#include "modify/remove_force_amoeba.h"
#include "topology/topo_serialize.h"

#include "MLPForce.h"

auto main(int argc, char *argv[]) -> int {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    const auto opt = ParseCLI(argc, argv);
    const InpOptions inp = ParseInpFile(opt.input_file);

    OpenMM::Platform &platform = SetupPlatform(opt.platform_name, opt.threads);
    std::cout << "\n" << std::flush;

    std::cout << "-------  OpenMM System Built Up  -------" << std::endl;
    auto objects = BuildAmoebaSimulationObjects(opt, inp);
    const Topology &topo = objects.topo;

    // 汇报信息
    const int num_residues =
        topo.res_idx.empty()
            ? 0
            : *std::max_element(topo.res_idx.begin(), topo.res_idx.end()) + 1;
    std::cout << "Particles: " << objects.system->getNumParticles()
              << ", Forces: " << objects.system->getNumForces() << std::endl;
    std::cout << "Topology: " << topo.n << " atoms, " << num_residues
              << " residues, " << topo.expair.size() << " exceptions"
              << std::endl;

    const auto regions = ParseRegions(inp, num_residues);
    const auto region_atoms = RegionAtoms(regions, topo);
    TopoNecessary(objects.topo, regions);

    // 去除重复的力 (AMOEBA 版)
    RemoveAmoebaBondedForces(*objects.system, region_atoms);
    std::cout << "Corresponding modification applied." << std::endl;

    // 加载 MLP 通道 Force: 坐标/盒子经共享内存透传给外部 client,
    // 分片/推理/修正全部在 client 侧完成.
    const std::string shm_name = inp.GetOne("shm", "mlp0");
    auto *mlp_force = new MLP::MLPForce(shm_name);
    mlp_force->setTopoBlob(TopoSerialize(topo));
    objects.system->addForce(mlp_force);
    std::cout << "MLPForce added to System (shm name: " << shm_name << ")."
              << std::endl;

    // 力组必须在 Context 创建前设好, 单点分项能量按组读取.
    md::AssignAmoebaForceGroups(*objects.system, *mlp_force);
    std::cout << "Force groups set." << std::endl;

    // 组建 Context, 并将初始状态应用到 Context 中
    OpenMM::Context context(*objects.system, *objects.integrator, platform);
    context.setState(*objects.init_state);
    std::cout << "Initial state applied to context." << std::endl;

    md::RunOptions run;
    run.steps = inp.GetInt("steps", 0);
    run.interval = inp.GetInt("interval", 1);
    run.minimize = inp.GetInt("minimize", 0) != 0;
    run.minimize_tolerance = inp.GetDouble("minimize_tol", 10.0);
    run.minimize_max_iterations = inp.GetInt("minimize_steps", 0);
    run.traj = opt.traj_file;
    run.format = md::FormatFromTraj(opt.traj_file);
    run.pbc = objects.system->usesPeriodicBoundaryConditions();
    run.restart = opt.restart_file;

    if (opt.sp) {
        md::SinglePoint(context, run, topo.type);
    } else {
        md::Dynamics(objects.integrator.get(), context, run, topo.type);
    }

    return 0;
}
