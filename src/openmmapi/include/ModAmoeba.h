#pragma once

#include <memory>
#include <vector>

#include <openmm/Context.h>
#include <openmm/Force.h>
#include <openmm/OpenMMException.h>

namespace Modify {
class ModAmoebaImpl;

// 溶质 AMOEBA 扣除与片段间长程修正，返回 -E_sol + E_LR：
//   - E_sol：溶质 Context 的全部作用（溶质自己做极化）
//   - E_LR：指定原子对 S 上的 multipole 静电、片段间诱导与 vdW，均不截断、
//     非周期；vdW 势函数取自溶质 Context 的 AmoebaVdwForce。
//     G_i 为 S 中与 i 成对的原子（即其他片段）在 i 处的永久多极场，片段内的
//     永久场不进入；T 为完整溶质（全部原子对，含片段内）的偶极场张量，与
//     OpenMM 原生诱导场一样不做共价排除或缩放。诱导偶极 nu 的求法跟随溶质的
//     极化类型：
//       Mutual：nu_i = alpha_i (G_i + (T nu)_i) / kc，即 A_full nu = G，
//               A_full = kc alpha^-1 - T 为完整溶质的极化矩阵；收敛阈值与最大
//               迭代数取自溶质的 mutualInducedTargetEpsilon /
//               mutualInducedMaxIterations，不收敛或 A_full 非正定时报错；
//       Direct：nu_i = alpha_i G_i / kc，诱导偶极之间不相互作用；
//       Extrapolated：S 非空时拒绝。
//     nu 是极化泛函
//       F = E_pp + kc nu·alpha^-1·nu / 2 - nu·G [- nu·T·nu / 2]
//     的驻点，诱导能为 -nu·G / 2 = -G·A_full^-1·G / 2，即完整 AMOEBA 极化能
//     中纯片段间的一项（不混入片段内永久场）。由包络定理能量与力共轭：Direct
//     与 SCF 收敛极限下严格成立，有限阈值下力保留小的响应残差，能量误差为
//     二阶
// 多极矩、极化率、坐标轴、极化类型与 vdW 参数全部取自溶质 Context 的 System，
// 没有第二个来源。溶质 Context 须非周期，多极与 vdW 均为 NoCutoff；此时 S 取
// 全部片段间对，S 上的永久静电与 vdW 与 E_sol 中的对应部分严格对消；极化部分
// 则是扣除溶质整体的极化能，换成片段间的诱导能
class ModAmoeba : public OpenMM::Force {
  public:
    ModAmoeba() = default;

    [[nodiscard]] auto createImpl() const -> OpenMM::ForceImpl * override;
    [[nodiscard]] auto usesPeriodicBoundaryConditions() const -> bool override {
        return false;
    }

    [[nodiscard]] auto getSoluteToFull() const -> const std::vector<int> &;
    auto setSoluteToFull(const std::vector<int> &solute_to_full) -> void;

    [[nodiscard]] auto getNonbondedI() const -> const std::vector<int> &;
    auto setNonbondedI(const std::vector<int> &nb_i) -> void;

    [[nodiscard]] auto getNonbondedJ() const -> const std::vector<int> &;
    auto setNonbondedJ(const std::vector<int> &nb_j) -> void;

    [[nodiscard]] auto getSoluteContext() const -> OpenMM::Context &;
    auto
    setSoluteContext(const std::shared_ptr<OpenMM::Context> &solute_context)
        -> void;

  private:
    std::shared_ptr<OpenMM::Context> solute_context;
    std::vector<int> solute_to_full;
    std::vector<int> nb_i;
    std::vector<int> nb_j;
};

inline auto ModAmoeba::getSoluteToFull() const -> const std::vector<int> & {
    return solute_to_full;
}

inline auto ModAmoeba::setSoluteToFull(const std::vector<int> &solute_to_full)
    -> void {
    this->solute_to_full = solute_to_full;
}

inline auto ModAmoeba::getNonbondedI() const -> const std::vector<int> & {
    return nb_i;
}

inline auto ModAmoeba::setNonbondedI(const std::vector<int> &nb_i) -> void {
    this->nb_i = nb_i;
}

inline auto ModAmoeba::getNonbondedJ() const -> const std::vector<int> & {
    return nb_j;
}

inline auto ModAmoeba::setNonbondedJ(const std::vector<int> &nb_j) -> void {
    this->nb_j = nb_j;
}

inline auto ModAmoeba::getSoluteContext() const -> OpenMM::Context & {
    if (!solute_context) {
        throw OpenMM::OpenMMException("ModAmoeba: solute Context is not set");
    }
    return *solute_context;
}

inline auto ModAmoeba::setSoluteContext(
    const std::shared_ptr<OpenMM::Context> &solute_context) -> void {
    this->solute_context = solute_context;
}

} // namespace Modify
