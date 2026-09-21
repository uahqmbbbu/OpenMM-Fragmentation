#ifndef MODIFY_REMOVE_FORCE_H_
#define MODIFY_REMOVE_FORCE_H_

// 区域力移除工具. 坐标约定: 内部统一 0-based (TopoFromPDB/TopoFromAmber 与
// OpenMM 粒子/残基编号一致), 面向用户的 inp 文件为 1-based, 换算在
// ParseRegions 入口完成.

#include <stdexcept>
#include <string>

#include "entrance/topo.h"

#include <openmm/HarmonicAngleForce.h>
#include <openmm/HarmonicBondForce.h>
#include <openmm/PeriodicTorsionForce.h>

// 按名称查找力并转换为期望类型; 力不存在返回 nullptr (无需移除),
// 存在但类型不符则报错.
template <typename ForceType>
inline ForceType *FindTypedForce(OpenMM::System &system,
                                 const std::string &name) {
    OpenMM::Force *force = FindForce(system, name);
    if (force == nullptr) { return nullptr; }
    auto *typed = dynamic_cast<ForceType *>(force);
    if (typed == nullptr) {
        throw std::runtime_error("ERROR: force has unexpected type: " + name);
    }
    return typed;
}

// regions 为内部 0-based 残基闭区间, 返回每个区域内的 0-based 原子编号集合.
inline std::vector<std::set<int>>
RegionAtoms(const std::vector<std::pair<int, int>> &regions,
            const Topology &topo) {
    std::vector<std::set<int>> region_atoms(regions.size());
    for (const auto &id : topo.index) {
        auto &res = topo.res_idx[id];
        for (std::size_t i = 0; i < regions.size(); ++i) {
            auto &region = regions[i];
            if (region.first <= res and res <= region.second) {
                region_atoms[i].insert(id);
            }
        }
    }
    return region_atoms;
}

inline auto RemoveBond(OpenMM::System &init_system,
                       const std::vector<std::set<int>> &exclusion) -> void {
    OpenMM::HarmonicBondForce *bonds =
        FindTypedForce<OpenMM::HarmonicBondForce>(init_system,
                                                  "HarmonicBondForce");
    if (bonds == nullptr) { return; }

    const int nbonds = bonds->getNumBonds();
    for (int i = 0; i < nbonds; ++i) {
        int p1, p2;
        double length, k;
        bonds->getBondParameters(i, p1, p2, length, k);
        for (const auto &ex : exclusion) {
            if (ex.count(p1) and ex.count(p2)) {
                bonds->setBondParameters(i, p1, p2, length, 0.0);
            }
        }
    }
}

inline auto RemoveAngle(OpenMM::System &init_system,
                        const std::vector<std::set<int>> &exclusion) -> void {
    OpenMM::HarmonicAngleForce *angles =
        FindTypedForce<OpenMM::HarmonicAngleForce>(init_system,
                                                   "HarmonicAngleForce");
    if (angles == nullptr) { return; }

    const int nangles = angles->getNumAngles();
    for (int i = 0; i < nangles; ++i) {
        int p1, p2, p3;
        double angle, k;
        angles->getAngleParameters(i, p1, p2, p3, angle, k);
        for (const auto &ex : exclusion) {
            if (ex.count(p1) and ex.count(p2) and ex.count(p3)) {
                angles->setAngleParameters(i, p1, p2, p3, angle, 0.0);
            }
        }
    }
}

inline auto RemoveDihedral(OpenMM::System &init_system,
                           const std::vector<std::set<int>> &exclusion)
    -> void {

    OpenMM::PeriodicTorsionForce *dihedrals =
        FindTypedForce<OpenMM::PeriodicTorsionForce>(init_system,
                                                     "PeriodicTorsionForce");
    if (dihedrals == nullptr) { return; }

    const int ndihedrals = dihedrals->getNumTorsions();
    for (int i = 0; i < ndihedrals; ++i) {
        int p1, p2, p3, p4, period;
        double phase, k;
        dihedrals->getTorsionParameters(i, p1, p2, p3, p4, period, phase, k);
        for (const auto &ex : exclusion) {
            if (ex.count(p1) and ex.count(p2) and ex.count(p3) and
                ex.count(p4)) {
                dihedrals->setTorsionParameters(i, p1, p2, p3, p4, period,
                                                phase, 0.0);
            }
        }
    }
}

#endif // MODIFY_REMOVE_FORCE_H_
