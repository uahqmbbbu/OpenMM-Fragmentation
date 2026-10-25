#pragma once
// AMOEBA (TinkerFiles 路径) 体系的区域成键项置零, 与 remove_force.h 平行.
// TinkerFiles 生成的成键力是核心类 (CustomBondForce/CustomAngleForce/
// CustomCompoundBondForce/HarmonicBondForce/PeriodicTorsionForce), 名字带
// Amoeba 前缀; 为不受命名影响, 这里全部按类型匹配. 插件类
// AmoebaTorsionTorsionForce 需要链接 OpenMMAmoeba (CMake 里已接).

#include <algorithm>
#include <iostream>
#include <map>
#include <set>
#include <vector>

#include "remove_force.h" // RegionAtoms / FindForce

#include <openmm/AmoebaTorsionTorsionForce.h>
#include <openmm/CustomAngleForce.h>
#include <openmm/CustomBondForce.h>
#include <openmm/CustomCompoundBondForce.h>
#include <openmm/HarmonicAngleForce.h>
#include <openmm/HarmonicBondForce.h>
#include <openmm/PeriodicTorsionForce.h>

// AMOEBA 插件的序列化代理注册入口. 符号在 libOpenMMAmoeba 里, 但 conda
// 包的头文件没有声明它, 这里自行声明. 在 C++ 侧反序列化含 Amoeba*Force
// 的 system XML 之前必须调用一次 (重复调用安全).
extern "C" void registerAmoebaSerializationProxies();
inline auto RegisterAmoebaProxies() -> void {
    registerAmoebaSerializationProxies();
}

// 按类型收集所有力实例; AmoebaInPlaneAngle/StretchBend 等同类型力
// 可能有多份, 不能按名字只取第一个.
template <typename ForceType>
inline auto FindAllForcesOfType(OpenMM::System &system)
    -> std::vector<ForceType *> {
    std::vector<ForceType *> forces;
    for (int i = 0; i < system.getNumForces(); ++i) {
        auto *typed = dynamic_cast<ForceType *>(&system.getForce(i));
        if (typed != nullptr) { forces.push_back(typed); }
    }
    return forces;
}

inline auto ZeroedParams(std::vector<double> params) -> std::vector<double> {
    std::fill(params.begin(), params.end(), 0.0);
    return params;
}

namespace amoeba_detail {

template <typename ParticleList>
inline auto FullyInside(const ParticleList &particles,
                        const std::set<int> &ex) -> bool {
    return std::all_of(particles.begin(), particles.end(),
                       [&](int p) { return ex.count(p) > 0; });
}

} // namespace amoeba_detail

inline auto RemoveAmoebaBond(OpenMM::System &system,
                             const std::vector<std::set<int>> &exclusion)
    -> void {
    for (auto *bonds : FindAllForcesOfType<OpenMM::CustomBondForce>(system)) {
        for (int i = 0; i < bonds->getNumBonds(); ++i) {
            int p1, p2;
            std::vector<double> params;
            bonds->getBondParameters(i, p1, p2, params);
            for (const auto &ex : exclusion) {
                if (ex.count(p1) and ex.count(p2)) {
                    bonds->setBondParameters(i, p1, p2, ZeroedParams(params));
                }
            }
        }
    }
}

inline auto RemoveAmoebaAngle(OpenMM::System &system,
                              const std::vector<std::set<int>> &exclusion)
    -> void {
    for (auto *angles : FindAllForcesOfType<OpenMM::CustomAngleForce>(system)) {
        for (int i = 0; i < angles->getNumAngles(); ++i) {
            int p1, p2, p3;
            std::vector<double> params;
            angles->getAngleParameters(i, p1, p2, p3, params);
            for (const auto &ex : exclusion) {
                if (ex.count(p1) and ex.count(p2) and ex.count(p3)) {
                    angles->setAngleParameters(i, p1, p2, p3,
                                               ZeroedParams(params));
                }
            }
        }
    }
}

// InPlaneAngle/OutOfPlaneBend/StretchBend/StretchTorsion/AngleTorsion/
// PiTorsion 都是 CustomCompoundBondForce, 逐实例逐条处理.
inline auto RemoveAmoebaCompoundBond(
    OpenMM::System &system, const std::vector<std::set<int>> &exclusion)
    -> void {
    for (auto *terms :
         FindAllForcesOfType<OpenMM::CustomCompoundBondForce>(system)) {
        for (int i = 0; i < terms->getNumBonds(); ++i) {
            std::vector<int> particles;
            std::vector<double> params;
            terms->getBondParameters(i, particles, params);
            for (const auto &ex : exclusion) {
                if (amoeba_detail::FullyInside(particles, ex)) {
                    terms->setBondParameters(i, particles,
                                             ZeroedParams(params));
                }
            }
        }
    }
}

// Urey-Bradley 复用 HarmonicBondForce, 扭转是 PeriodicTorsionForce.
inline auto RemoveAmoebaHarmonicBond(
    OpenMM::System &system, const std::vector<std::set<int>> &exclusion)
    -> void {
    for (auto *bonds : FindAllForcesOfType<OpenMM::HarmonicBondForce>(system)) {
        for (int i = 0; i < bonds->getNumBonds(); ++i) {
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
}

inline auto RemoveAmoebaHarmonicAngle(
    OpenMM::System &system, const std::vector<std::set<int>> &exclusion)
    -> void {
    for (auto *angles :
         FindAllForcesOfType<OpenMM::HarmonicAngleForce>(system)) {
        for (int i = 0; i < angles->getNumAngles(); ++i) {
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
}

inline auto RemoveAmoebaTorsion(OpenMM::System &system,
                                const std::vector<std::set<int>> &exclusion)
    -> void {
    for (auto *dihedrals :
         FindAllForcesOfType<OpenMM::PeriodicTorsionForce>(system)) {
        for (int i = 0; i < dihedrals->getNumTorsions(); ++i) {
            int p1, p2, p3, p4, period;
            double phase, k;
            dihedrals->getTorsionParameters(i, p1, p2, p3, p4, period, phase,
                                            k);
            for (const auto &ex : exclusion) {
                if (ex.count(p1) and ex.count(p2) and ex.count(p3) and
                    ex.count(p4)) {
                    dihedrals->setTorsionParameters(i, p1, p2, p3, p4, period,
                                                    phase, 0.0);
                }
            }
        }
    }
}

// torsion-torsion 的能量参数存放在与相互作用分离的二维网格里; 该类没有
// add-grid 接口, 只有整张替换的 setTorsionTorsionGrid, 且一张网格可能被
// 多条相互作用共用. 因此仅当引用某张网格的相互作用全部落在区域内时才把
// 网格清零; 区域内外共用同一张网格时无法单独置零, 打印告警.
inline auto ZeroedTorsionTorsionGrid(const OpenMM::TorsionTorsionGrid &grid)
    -> OpenMM::TorsionTorsionGrid {
    OpenMM::TorsionTorsionGrid zeroed = grid;
    for (auto &row : zeroed) {
        for (auto &cell : row) {
            std::fill(cell.begin(), cell.end(), 0.0);
        }
    }
    return zeroed;
}

inline auto RemoveAmoebaTorsionTorsion(
    OpenMM::System &system, const std::vector<std::set<int>> &exclusion)
    -> void {
    for (auto *torsions :
         FindAllForcesOfType<OpenMM::AmoebaTorsionTorsionForce>(system)) {
        const int nterms = torsions->getNumTorsionTorsions();
        std::map<int, int> grid_total;  // 每张网格被多少条相互作用引用
        std::map<int, int> grid_inside; // 其中多少条在区域内
        for (int i = 0; i < nterms; ++i) {
            int p1, p2, p3, p4, p5, chiral, grid;
            torsions->getTorsionTorsionParameters(i, p1, p2, p3, p4, p5,
                                                  chiral, grid);
            grid_total[grid] += 1;
            for (const auto &ex : exclusion) {
                if (ex.count(p1) and ex.count(p2) and ex.count(p3) and
                    ex.count(p4) and ex.count(p5)) {
                    grid_inside[grid] += 1;
                }
            }
        }
        for (const auto &[grid, inside] : grid_inside) {
            if (inside == grid_total[grid]) {
                torsions->setTorsionTorsionGrid(
                    grid, ZeroedTorsionTorsionGrid(
                              torsions->getTorsionTorsionGrid(grid)));
            } else {
                std::cerr << "WARNING: AmoebaTorsionTorsionForce 的网格 "
                          << grid << " 被区域内外共用, 无法单独置零; 区域内 "
                          << inside << "/" << grid_total[grid]
                          << " 条 torsion-torsion 的能量会重复计算"
                          << std::endl;
            }
        }
    }
}

// AMOEBA 区域内全部成键项置零入口. 非键项 (AmoebaMultipoleForce/
// AmoebaVdwForce/...) 不在此处理, 由 client 侧扣除.
inline auto RemoveAmoebaBondedForces(
    OpenMM::System &system, const std::vector<std::set<int>> &exclusion)
    -> void {
    RemoveAmoebaBond(system, exclusion);
    RemoveAmoebaAngle(system, exclusion);
    RemoveAmoebaCompoundBond(system, exclusion);
    RemoveAmoebaHarmonicBond(system, exclusion);
    RemoveAmoebaHarmonicAngle(system, exclusion);
    RemoveAmoebaTorsion(system, exclusion);
    RemoveAmoebaTorsionTorsion(system, exclusion);
}
