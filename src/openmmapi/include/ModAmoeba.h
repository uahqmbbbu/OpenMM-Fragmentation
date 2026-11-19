#pragma once

#include <memory>
#include <vector>

#include <openmm/Context.h>
#include <openmm/Force.h>
#include <openmm/OpenMMException.h>

namespace Modify {
class ModAmoebaImpl;

// 溶质 AMOEBA 扣除与片段间长程修正，返回 -E_sol + E_LR：
//   - E_sol：溶质 Context 的全部作用（溶质自己做 SCF，诱导偶极为 mu_sol）
//   - E_LR：指定原子对上的 multipole + 诱导偶极（mu_sol）静电与 vdW，
//     均不截断、非周期；vdW 势函数取自溶质 Context 的 AmoebaVdwForce
// 多极矩、坐标轴与 vdW 参数全部取自溶质 Context 的 System，没有第二个来源。
// 溶质 Context 须非周期，多极与 vdW 均为 NoCutoff；此时原子对取全部片段间
// 对，能量上 -E_sol + E_LR = -E_intra，其中 E_intra 是用 mu_sol 计算的片段
// 内原子对之和（及成键项），不是各片段单独做 SCF 的能量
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
