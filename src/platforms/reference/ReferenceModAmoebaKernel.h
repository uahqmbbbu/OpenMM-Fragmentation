#pragma once

#include <string>
#include <utility>
#include <vector>

#include "ModAmoebaKernel.h"
#include "ReferenceModAmoebaTypes.h"
#include "ReferenceModAmoebaVdw.h"

#include <openmm/Vec3.h>

namespace OpenMM {
class AmoebaMultipoleForce;
class Context;
} // namespace OpenMM

namespace Modify {
// AMOEBA 溶质扣除与长程修正，返回 -E_sol + E_LR：
//   - 溶质 Context 给出 -E_sol、-F_sol 及其 SCF 诱导偶极 mu_sol
//   - 在溶质片段间的非键对上计算 permanent multipole + mu_sol 的静电作用，
//     以及 vdW。mu_sol 视为固定，不参与、也不反向影响极化
class ReferenceModAmoebaKernel : public ModAmoebaKernel {
  public:
    ReferenceModAmoebaKernel(std::string name, const OpenMM::Platform &platform)
        : ModAmoebaKernel(std::move(name), platform) {}

    auto initialize(const OpenMM::System &system, const ModAmoeba &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    OpenMM::Context *solute_context{nullptr};
    // getInducedDipoles() 不是 const 成员，只能保存非 const 指针
    OpenMM::AmoebaMultipoleForce *solute_multipole{nullptr};

    int N{0};
    std::vector<int> solute_to_full;
    amoeba::VdwSettings vdw_settings;
    amoeba::VdwPotentialFunction vdw_potential{nullptr};

    // 初始化后不变的参数
    std::vector<amoeba::MultipoleSite> multipole_sites;
    std::vector<amoeba::VdwSite> vdw_sites;
    std::vector<amoeba::Pair> pairs;

    // 每步更新的工作区
    std::vector<OpenMM::Vec3> solute_positions;
    std::vector<OpenMM::Vec3> solute_induced_dipoles;
    std::vector<amoeba::LabMultipole> lab_multipoles;
    std::vector<OpenMM::Vec3> vdw_positions;
    std::vector<OpenMM::Vec3> torques;

    // E_LR 与 F_LR（溶质编号）
    double energy{0.0};
    std::vector<OpenMM::Vec3> forces;

    // Compute
    auto computeInteractions() -> void;
    auto updateSites() -> void;
    auto addVdwForce(int particle, const OpenMM::Vec3 &force) -> void;
};
} // namespace Modify
