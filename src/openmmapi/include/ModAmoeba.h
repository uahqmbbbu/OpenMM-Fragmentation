#pragma once

#include <memory>
#include <utility>
#include <vector>

#include <openmm/Force.h>
#include <openmm/System.h>

namespace Modify {
class ModAmoebaImpl;

// multipole 与诱导偶极静电对指定原子对不截断；vdW 的势函数与截断方式
// 取自溶质 System 的 AmoebaVdwForce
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

    [[nodiscard]] auto getSoluteSystem() const -> const OpenMM::System &;
    auto setSoluteSystem(std::unique_ptr<OpenMM::System> solute_system) -> void;

  private:
    std::vector<int> solute_to_full;
    std::vector<int> nb_i;
    std::vector<int> nb_j;
    std::unique_ptr<OpenMM::System> solute_system;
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

inline auto ModAmoeba::getSoluteSystem() const -> const OpenMM::System & {
    return *solute_system;
}

inline auto
ModAmoeba::setSoluteSystem(std::unique_ptr<OpenMM::System> solute_system)
    -> void {
    this->solute_system = std::move(solute_system);
}

} // namespace Modify
