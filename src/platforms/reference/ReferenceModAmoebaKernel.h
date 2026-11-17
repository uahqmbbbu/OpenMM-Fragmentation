#pragma once

#include <string>
#include <utility>
#include <vector>

#include "ModAmoebaKernel.h"
#include "ReferenceModAmoebaTypes.h"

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
    const ModAmoeba *mod_amoeba{nullptr};
    // getInducedDipoles() 不是 const 成员，只能保存非 const 指针
    OpenMM::AmoebaMultipoleForce *full_multipole{nullptr};

    int N{0};
    std::vector<int> solute_to_full;
    double vdw_cutoff_sq{0.0};

    // 初始化后不变的参数
    std::vector<amoeba::MultipoleSite> multipole_sites;
    std::vector<amoeba::VdwSite> vdw_sites;
    std::vector<amoeba::Pair> pairs;

    // 每步更新的工作区
    std::vector<OpenMM::Vec3> full_induced_dipoles;
    std::vector<OpenMM::Vec3> solute_positions;
    std::vector<OpenMM::Vec3> solute_induced_dipoles;
    std::vector<amoeba::LabMultipole> lab_multipoles;
    std::vector<OpenMM::Vec3> vdw_positions;
    std::vector<OpenMM::Vec3> torques;

    // 输出（溶质编号）
    double energy{0.0};
    std::vector<OpenMM::Vec3> forces;

    // Init
    auto extractParameters(const OpenMM::System &solute_system) -> void;

    // Compute
    auto computeInteractions() -> void;
    auto updateSites() -> void;
    auto addVdwForce(int particle, const OpenMM::Vec3 &force) -> void;
};
} // namespace Modify
