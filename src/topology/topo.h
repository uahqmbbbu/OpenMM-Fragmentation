#ifndef TOPOLOGY_TOPO_H_
#define TOPOLOGY_TOPO_H_

// 一步到位构建 Topology, 与原 frag-method-on-OpenMM 的
// "info 文件 -> AtomInfo -> Topology" 流程等价, 但无任何中间产物:
//   - TopoFromPDB / TopoFromAmber: 直接从结构文件提取残基归属
//     (即原 info 文件承载的信息), 填充 Topology 的结构字段
//   - TopoFillNonbonded: 从生成的 system 中的 NonbondedForce 提取
//     charge/sigma/epsilon/exception, 填充剩余字段
//
// 解析细节与原实现对齐:
//   - PDB: 定宽列解析 (ATOM/HETATM, 首个 model), 残基按
//     (链实例, chainID, resSeq, iCode) 归组, 同残基重名原子只留首个,
//     元素取 77-78 列, 缺失或非法时按原流程行为报错,
//     链取 22 列 chainID, 无链标识符时按 TER 分隔段顺序编号 (1,2,...),
//     对齐 openmm.app.internal.pdbstructure
//   - Amber parm7: 解析 %FLAG 段 (POINTERS/ATOM_NAME/RESIDUE_LABEL/
//     RESIDUE_POINTER/ATOMIC_NUMBER, 格式工具见 prmtop.h), 元素优先取
//     ATOMIC_NUMBER 段, 否则按 openmm.app.AmberPrmtopFile 的名称启发式
//     推断 (CL/NA/MG/ZN 前缀 -> 首字符单字母符号)
// 已知差异: openmm 的 pdbNames.xml 残基/原子名替换表未实现
// (标准残基不受影响).
// 调用方需保证 structure_file 与生成的 system 原子顺序一致 (同一来源).

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "element.h"
#include "prmtop.h"
#include "topology.h"
#include "util.h"

#include <openmm/Force.h>
#include <openmm/NonbondedForce.h>
#include <openmm/System.h>

inline auto FindConstForce(const OpenMM::System &system,
                           const std::string &name) -> const OpenMM::Force * {
    for (int i = 0; i < system.getNumForces(); ++i) {
        const OpenMM::Force &force = system.getForce(i);
        if (force.getName() == name) { return &force; }
    }
    return nullptr;
}

inline auto FindForce(OpenMM::System &system, const std::string &name)
    -> OpenMM::Force * {
    for (int i = 0; i < system.getNumForces(); ++i) {
        OpenMM::Force &force = system.getForce(i);
        if (force.getName() == name) return &force;
    }
    return nullptr;
}

// 从 PDB/PDBx 文件提取残基归属并填充 Topology 的结构字段.
inline auto TopoFromPDB(const std::string &pdb_file) -> Topology {
    std::ifstream in(pdb_file);
    if (!in) {
        throw std::runtime_error("ERROR: pdb file not opened: " + pdb_file);
    }

    auto column = [](const std::string &line, std::size_t pos,
                     std::size_t width) -> std::string {
        return pos < line.size() ? TrimField(line.substr(pos, width)) : "";
    };

    Topology topo;
    std::map<std::tuple<int, char, int, char>, int> residue_ids;
    std::vector<std::string> residue_names;
    std::set<std::pair<int, std::string>> seen_names; // (res_idx, name)
    int chain_instance = 0;
    bool first_model = true;

    std::string line;
    while (std::getline(in, line)) {
        const std::string record = TrimField(line.substr(0, 6));
        if (record == "ENDMDL") {
            first_model = false;
            continue;
        }
        if (record == "TER") {
            ++chain_instance;
            continue;
        }
        if (!first_model || (record != "ATOM" && record != "HETATM")) {
            continue;
        }

        const std::string name = column(line, 12, 4);
        const std::string res_name = column(line, 17, 3);
        const char chain_id = line.size() > 21 ? line[21] : ' ';
        const std::string res_seq_str = column(line, 22, 4);
        const int res_seq = res_seq_str.empty() ? 0 : std::stoi(res_seq_str);
        const char i_code = line.size() > 26 ? line[26] : ' ';

        const auto res_key =
            std::make_tuple(chain_instance, chain_id, res_seq, i_code);
        int res_idx;
        auto it = residue_ids.find(res_key);
        if (it == residue_ids.end()) {
            res_idx = static_cast<int>(residue_names.size());
            residue_ids[res_key] = res_idx;
            residue_names.push_back(res_name);
        } else {
            res_idx = it->second;
        }
        // openmm 丢弃与残基名不一致的记录
        if (residue_names[static_cast<std::size_t>(res_idx)] != res_name) {
            continue;
        }
        // 同一残基内重名原子只保留首次出现
        if (!seen_names.emplace(res_idx, name).second) { continue; }

        topo.index.push_back(topo.n);
        topo.names.push_back(name);
        topo.type.push_back(
            Element2TypeMap.at(CanonicalElement(column(line, 76, 2))));
        topo.res_idx.push_back(res_idx);
        topo.res_name.push_back(res_name);
        // 无链标识符时按 TER 分隔的链段顺序编号 (与 openmm 一致从 1 起)
        topo.chain.push_back(chain_id != ' '
                                 ? std::string(1, chain_id)
                                 : std::to_string(chain_instance + 1));
        ++topo.n;
    }

    if (topo.n == 0) {
        throw std::runtime_error("ERROR: no atoms parsed from pdb file: " +
                                 pdb_file);
    }
    return topo;
}

// 从 Amber parm7 文件提取残基归属并填充 Topology 的结构字段:
// 单一链 (id "1", 与 openmm addChain 缺省命名一致), 残基按
// RESIDUE_POINTER 划分.
inline auto TopoFromAmber(const std::string &parm7_file) -> Topology {
    // 先扫一遍段名, 判断可选的 ATOMIC_NUMBER 段是否存在
    // (它位于 RESIDUE_LABEL 之前, 顺序读取时需要预先知道)
    bool has_atomic_number = false;
    {
        std::ifstream scan(parm7_file);
        std::string line;
        while (std::getline(scan, line)) {
            if (line.rfind("%FLAG ATOMIC_NUMBER", 0) == 0) {
                has_atomic_number = true;
                break;
            }
        }
    }

    std::ifstream in(parm7_file);
    if (!in) {
        throw std::runtime_error("ERROR: parm7 file not opened: " + parm7_file);
    }

    const auto pointers =
        prmtop::ReadValues<long>(in, prmtop::SeekSection(in, "POINTERS"), 12);
    const long num_atoms = pointers[0];
    const long num_residues = pointers[11];

    const auto atom_names = prmtop::ReadValues<std::string>(
        in, prmtop::SeekSection(in, "ATOM_NAME"), num_atoms);

    // 元素: 优先 ATOMIC_NUMBER 段, 否则按名称推断
    std::vector<long> atomic_numbers;
    if (has_atomic_number) {
        atomic_numbers = prmtop::ReadValues<long>(
            in, prmtop::SeekSection(in, "ATOMIC_NUMBER"), num_atoms);
    }

    const auto residue_labels = prmtop::ReadValues<std::string>(
        in, prmtop::SeekSection(in, "RESIDUE_LABEL"), num_residues);

    const auto residue_pointers = prmtop::ReadValues<long>(
        in, prmtop::SeekSection(in, "RESIDUE_POINTER"), num_residues);

    Topology topo;
    topo.n = static_cast<int>(num_atoms);
    topo.index.reserve(static_cast<std::size_t>(num_atoms));
    topo.names.reserve(static_cast<std::size_t>(num_atoms));
    topo.type.reserve(static_cast<std::size_t>(num_atoms));
    topo.res_idx.reserve(static_cast<std::size_t>(num_atoms));
    topo.res_name.reserve(static_cast<std::size_t>(num_atoms));
    topo.chain.reserve(static_cast<std::size_t>(num_atoms));

    long res = 0;
    for (long i = 0; i < num_atoms; ++i) {
        while (res + 1 < num_residues &&
               residue_pointers[static_cast<std::size_t>(res + 1)] <= i + 1) {
            ++res;
        }
        const std::string &atom_name = atom_names[static_cast<std::size_t>(i)];
        std::string element;
        if (has_atomic_number) {
            element = ElementFromAtomicNumber(
                atomic_numbers[static_cast<std::size_t>(i)]);
        } else {
            element = AmberElementFromName(atom_name);
        }

        topo.index.push_back(static_cast<int>(i));
        topo.names.push_back(atom_name);
        topo.type.push_back(Element2TypeMap.at(element));
        topo.res_idx.push_back(static_cast<int>(res));
        topo.res_name.push_back(residue_labels[static_cast<std::size_t>(res)]);
        topo.chain.emplace_back("1"); // AmberPrmtopFile 的单一链 id 为 "1"
    }
    return topo;
}

// 非键参数: 从生成的 system 提取
// 从 system 的 NonbondedForce 提取 charge/sigma/epsilon/exception
// 并填充 Topology 的剩余字段.
inline auto TopoFillNonbonded(Topology &topo, const OpenMM::System &system)
    -> void {
    if (topo.n != system.getNumParticles()) {
        throw std::runtime_error(
            "ERROR: structure file atom count does not match system");
    }
    const auto *nonbonded = dynamic_cast<const OpenMM::NonbondedForce *>(
        FindConstForce(system, "NonbondedForce"));
    if (nonbonded == nullptr) {
        throw std::runtime_error("ERROR: NonbondedForce not found in system");
    }

    const auto n = static_cast<std::size_t>(topo.n);
    topo.charge.reserve(n);
    topo.sigma.reserve(n);
    topo.epsilon.reserve(n);
    for (int i = 0; i < topo.n; ++i) {
        double charge, sigma, epsilon;
        nonbonded->getParticleParameters(i, charge, sigma, epsilon);
        topo.charge.push_back(charge);
        topo.sigma.push_back(sigma);
        topo.epsilon.push_back(epsilon);
    }

    const int num_exceptions = nonbonded->getNumExceptions();
    topo.expair.reserve(static_cast<std::size_t>(num_exceptions));
    topo.expair_charge_prod.reserve(static_cast<std::size_t>(num_exceptions));
    topo.expair_epsilon.reserve(static_cast<std::size_t>(num_exceptions));
    topo.expair_sigma.reserve(static_cast<std::size_t>(num_exceptions));
    for (int i = 0; i < num_exceptions; ++i) {
        int p1, p2;
        double charge_prod, sigma, epsilon;
        nonbonded->getExceptionParameters(i, p1, p2, charge_prod, sigma,
                                          epsilon);
        if (p1 > p2) { std::swap(p1, p2); }
        topo.expair.push_back({p1, p2});
        topo.expair_charge_prod.push_back(charge_prod);
        topo.expair_epsilon.push_back(epsilon);
        topo.expair_sigma.push_back(sigma);
    }
}

// 统计 region 内原子数。这些原子必须正好是 [0, necessary_n):
// 序列化只下发这段前缀, 中间夹了区域外原子就无法按前缀截断。
inline auto TopoNecessary(Topology &topo,
                          const std::vector<std::pair<int, int>> &regions)
    -> int {
    int count = 0;
    for (const auto &idx : topo.index) {
        const int res = topo.res_idx[idx];
        bool is_necessary = false;
        for (const auto &region : regions) {
            if (res >= region.first && res <= region.second) {
                is_necessary = true;
                break;
            }
        }
        if (!is_necessary) { continue; }
        if (idx != count) {
            throw std::runtime_error(
                "TopoNecessary: necessary atoms must be the prefix "
                "[0, necessary_n)");
        }
        ++count;
    }
    topo.necessary_n = count;
    return topo.necessary_n;
}

#endif // TOPOLOGY_TOPO_H_
