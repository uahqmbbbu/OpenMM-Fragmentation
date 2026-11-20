#pragma once

#include <string>
#include <utility>
#include <vector>

#include "ModAmoebaKernel.h"
#include "ReferenceModAmoebaTypes.h"
#include "ReferenceModAmoebaVdw.h"

#include <openmm/Vec3.h>

namespace OpenMM {
class Context;
} // namespace OpenMM

namespace Modify {
// AMOEBA 溶质扣除与长程修正，返回 -E_sol + E_LR：
//   - 溶质 Context 给出 -E_sol、-F_sol
//   - 在溶质片段间的非键对 S 上计算 permanent multipole + 诱导偶极 nu 的静电
//     作用，以及 vdW。G 为 S 上的永久多极场（片段内的永久场不进入），T 为
//     完整溶质（全部 N(N-1)/2 个原子对，含片段内）的偶极场张量：
//       Direct 溶质：nu = alpha G / kc，诱导偶极之间不相互作用；
//       Mutual 溶质：nu = alpha (G + T nu) / kc，即 A nu = G，
//                    A = kc alpha^-1 - T 为完整溶质的极化矩阵；预条件共轭梯度
//                    迭代到自洽，以上一步的 nu 为初值。
//     nu 是极化泛函 F = E_pp + kc nu·alpha^-1·nu / 2 - nu·G [- nu·T·nu / 2]
//     的驻点，能量为 F[nu]（驻点上即 E_pp - G·A^-1·G / 2，正是完整 AMOEBA
//     极化能中纯片段间的一项），由包络定理力不需要 dnu/dx 项：永久–永久、
//     永久–诱导与 vdW 的力只在 S 上，诱导–诱导的力遍历全部溶质原子对。
//     能量与力共轭（SCF 收敛极限下严格成立，有限阈值下力保留小的响应残差，
//     能量误差为二阶）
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

    int N{0};
    std::vector<int> solute_to_full;
    amoeba::VdwPotentialFunction vdw_potential{nullptr};
    amoeba::Polarization polarization;

    // 初始化后不变的参数
    std::vector<amoeba::MultipoleSite> multipole_sites;
    std::vector<amoeba::VdwSite> vdw_sites;
    std::vector<amoeba::Pair> pairs;

    // 每步更新的工作区
    std::vector<OpenMM::Vec3> solute_positions;
    std::vector<OpenMM::Vec3> fields;
    std::vector<amoeba::LabMultipole> lab_multipoles;
    std::vector<OpenMM::Vec3> vdw_positions;
    std::vector<OpenMM::Vec3> torques;
    // 片段间诱导偶极 nu，跨步保留作为 mutual SCF 的初值
    std::vector<OpenMM::Vec3> induced_dipoles;
    // mutual SCF（共轭梯度）的残差、预条件残差、搜索方向与 T p
    std::vector<OpenMM::Vec3> residual;
    std::vector<OpenMM::Vec3> preconditioned;
    std::vector<OpenMM::Vec3> direction;
    std::vector<OpenMM::Vec3> dipole_field;
    // F[nu] 与成对公式能量之差 -nu·r / 2，Direct 时恒为零
    double residual_energy{0.0};

    // E_LR 与 F_LR（溶质编号）
    double energy{0.0};
    std::vector<OpenMM::Vec3> forces;

    // Compute
    auto computeInteractions() -> void;
    auto updateSites() -> void;
    auto induceDipoles() -> void;
    auto solveMutualDipoles() -> void;
    auto applyDipoleField(const std::vector<OpenMM::Vec3> &dipoles,
                          std::vector<OpenMM::Vec3> &result) -> void;
    auto addVdwForce(int particle, const OpenMM::Vec3 &force) -> void;
};
} // namespace Modify
