#pragma once
// AMOEBA/TinkerFiles 路径的 SimulationObjects 构建, 与 enter.h 平行.
//
// -s 约定: topo.pdb struct.xyz param.prm [more.prm/.key ...]
//   - pdb 提供残基归属 (TopoFromPDB), 必须与 xyz 原子数/顺序一致
//   - xyz + prm/key 经 openmm.app.TinkerFiles 建体系 (AMOEBA only)
// --system/--state/--integ 齐全时跳过生成直接用, 与 enter.h 相同.

#include <string>
#include <vector>

#include "enter.h"
#include "entrance/build_system_tinker.h"
#include "modify/remove_force_amoeba.h" // RegisterAmoebaProxies

// AMOEBA 体系没有 NonbondedForce, client 侧的近程非键扣除尚未适配
// 多极矩/诱导偶极; 先用全零占位保证序列化与扣除代码不崩 (扣除能量恒为 0,
// 物理上不正确, 见 README/文档的 AMOEBA 适配说明).
inline auto TopoFillAmoebaPlaceholder(Topology &topo,
                                      const OpenMM::System &system) -> void {
    if (topo.n != system.getNumParticles()) {
        throw std::runtime_error(
            "ERROR: pdb atom count does not match tinker system");
    }
    topo.charge.assign(static_cast<std::size_t>(topo.n), 0.0);
    topo.sigma.assign(static_cast<std::size_t>(topo.n), 0.0);
    topo.epsilon.assign(static_cast<std::size_t>(topo.n), 0.0);
}

inline auto BuildAmoebaSimulationObjects(const CliOptions &opt,
                                         const InpOptions &inp)
    -> SimulationObjects {
    // 反序列化 Amoeba*Force 之前必须注册插件代理
    RegisterAmoebaProxies();

    if (opt.system_files.size() < 3) {
        throw std::runtime_error(
            "ERROR: -s expects topo.pdb + tinker xyz + prm/key files");
    }
    const std::string &pdb = opt.system_files[0];
    const std::string &xyz = opt.system_files[1];
    const std::vector<std::string> prm(opt.system_files.begin() + 2,
                                       opt.system_files.end());
    const std::string pdb_ext = ToLower(path_util::Extension(pdb));
    if (pdb_ext != ".pdb" && pdb_ext != ".pdbx" && pdb_ext != ".cif") {
        throw std::runtime_error("ERROR: first -s file must be a pdb: " + pdb);
    }
    if (ToLower(path_util::Extension(xyz)) != ".xyz") {
        throw std::runtime_error("ERROR: second -s file must be a tinker xyz: " +
                                 xyz);
    }

    // 任一 XML 缺失时走 TinkerFiles 生成流程, 齐全时直接使用
    BuiltXmls built;
    if (opt.system_xml.empty() || opt.state_xml.empty() ||
        opt.integrator_xml.empty()) {
        auto setup = BuildTinkerSetupFromInp(inp);
        setup.platform_name = opt.platform_name;
        std::cout << "Structure source: Tinker " << xyz << " + prm/key"
                  << std::endl;
        built = BuildXmlsFromTinker(setup, xyz, prm);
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

    objects.topo = TopoFromPDB(pdb);
    TopoFillAmoebaPlaceholder(objects.topo, *objects.system);
    return objects;
}
