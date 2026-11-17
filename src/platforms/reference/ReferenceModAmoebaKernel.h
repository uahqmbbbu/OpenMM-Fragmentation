#pragma once

#include <array>
#include <string>
#include <utility>
#include <vector>

#include "ModAmoebaKernel.h"

#include <openmm/System.h>
#include <openmm/Vec3.h>

namespace OpenMM {
class AmoebaMultipoleForce;
} // namespace OpenMM

namespace Modify {
// AMOEBA 长程修正：在溶质片段间的非键对上计算 permanent multipole +
// 全体系诱导偶极的静电作用，以及 buffered 14-7 vdW。
// 诱导偶极直接取自 Full System Context 中已收敛的 SCF 结果，
// 不参与、也不反向影响极化。
class ReferenceModAmoebaKernel : public ModAmoebaKernel {
  public:
    ReferenceModAmoebaKernel(std::string name, const OpenMM::Platform &platform)
        : ModAmoebaKernel(std::move(name), platform) {}

    auto initialize(const OpenMM::System &system, const ModAmoeba &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    // ---- 粒子参数（初始化后不变） ----
    struct Multipole {
        double charge{0.0};
        std::array<double, 3> dipole{};
        std::array<double, 9> quadrupole{};
    };

    // 局部坐标系下的多极矩及定义该坐标系的轴原子
    struct MultipoleSite {
        Multipole local;
        int axis_type{5};
        int atom_z{-1};
        int atom_x{-1};
        int atom_y{-1};
        double thole{0.0};
        double damping_factor{0.0};
    };

    // vdW 作用位点沿 parent→particle 方向缩减
    struct VdwSite {
        int parent{-1};
        double reduction{0.0};
    };

    struct Pair {
        int i{-1};
        int j{-1};
        double sigma{0.0};
        double epsilon{0.0};
    };

    // ---- 每步更新的实验室坐标系数据 ----
    struct LabMultipole {
        OpenMM::Vec3 position{};
        Multipole multipole;
        OpenMM::Vec3 induced_dipole{};
        double thole{0.0};
        double damping_factor{0.0};
    };

    struct MultipolePairResult {
        double energy{0.0};
        OpenMM::Vec3 force_i{};
        OpenMM::Vec3 force_j{};
        OpenMM::Vec3 torque_i{};
        OpenMM::Vec3 torque_j{};
    };

    const ModAmoeba *mod_amoeba{nullptr};
    // getInducedDipoles() 不是 const 成员，只能保存非 const 指针
    OpenMM::AmoebaMultipoleForce *full_multipole{nullptr};

    int N{0};
    std::vector<int> solute_to_full;
    double vdw_cutoff_sq{0.0};

    std::vector<MultipoleSite> multipole_sites;
    std::vector<VdwSite> vdw_sites;
    std::vector<Pair> pairs;

    std::vector<OpenMM::Vec3> full_induced_dipoles;
    std::vector<OpenMM::Vec3> solute_positions;
    std::vector<OpenMM::Vec3> solute_induced_dipoles;
    std::vector<LabMultipole> lab_multipoles;
    std::vector<OpenMM::Vec3> vdw_positions;
    std::vector<OpenMM::Vec3> torques;

    double energy{0.0};
    std::vector<OpenMM::Vec3> forces;

    template <typename ForceType>
    static auto findForce(const OpenMM::System &system) -> const ForceType * {
        for (int i = 0; i < system.getNumForces(); ++i) {
            if (const auto *force =
                    dynamic_cast<const ForceType *>(&system.getForce(i))) {
                return force;
            }
        }
        return nullptr;
    }

    // Init
    auto extractParameters(const OpenMM::System &solute_system) -> void;

    // 主流程
    auto computeInteractions() -> void;
    auto updateSites() -> void;
    auto addVdwForce(int particle, const OpenMM::Vec3 &force) -> void;

    // Frame：局部坐标系 ↔ 实验室坐标系
    static auto rotateToLabFrame(const MultipoleSite &site, int particle,
                                 const std::vector<OpenMM::Vec3> &positions)
        -> Multipole;
    static auto mapTorqueToForces(const MultipoleSite &site, int particle,
                                  const std::vector<OpenMM::Vec3> &positions,
                                  const OpenMM::Vec3 &torque,
                                  std::vector<OpenMM::Vec3> &forces) -> void;

    // Multipole：单对多极 + 诱导偶极静电
    static auto computeMultipolePair(const LabMultipole &i,
                                     const LabMultipole &j)
        -> MultipolePairResult;
};
} // namespace Modify
