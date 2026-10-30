#pragma once

#include <memory>
#include <utility>
#include <vector>

#include <openmm/Force.h>
#include <openmm/System.h>

namespace Modify {
class ModNonbondedImpl;

class ModNonbonded : public OpenMM::Force {
  public:
    ModNonbonded() = default;

    [[nodiscard]] auto createImpl() const -> OpenMM::ForceImpl * override;
    [[nodiscard]] auto usesPeriodicBoundaryConditions() const -> bool override {
        return false;
    }

    [[nodiscard]] auto getSoluteToFull() const -> const std::vector<int> &;
    auto setSoluteToFull(const std::vector<int> &solute_to_full) -> void;

    [[nodiscard]] auto getCutoff() const -> double;
    auto setCutoff(double cutoff) -> void;

    [[nodiscard]] auto getNonbondedI() const -> const std::vector<int> &;
    auto setNonbondedI(const std::vector<int> &nb_i) -> void;

    [[nodiscard]] auto getNonbondedJ() const -> const std::vector<int> &;
    auto setNonbondedJ(const std::vector<int> &nb_j) -> void;

    [[nodiscard]] auto getSoluteSystem() const -> const OpenMM::System &;
    auto setSoluteSystem(std::unique_ptr<OpenMM::System> solute_system)
        -> void;

  private:
    std::vector<int> solute_to_full;
    double cutoff{0.0};
    std::vector<int> nb_i;
    std::vector<int> nb_j;
    std::unique_ptr<OpenMM::System> solute_system;
};

inline auto ModNonbonded::getSoluteToFull() const -> const std::vector<int> & {
    return solute_to_full;
}

inline auto
ModNonbonded::setSoluteToFull(const std::vector<int> &solute_to_full) -> void {
    this->solute_to_full = solute_to_full;
}

inline auto ModNonbonded::getCutoff() const -> double { return cutoff; }

inline auto ModNonbonded::setCutoff(double cutoff) -> void {
    this->cutoff = cutoff;
}

inline auto ModNonbonded::getNonbondedI() const -> const std::vector<int> & {
    return nb_i;
}

inline auto ModNonbonded::setNonbondedI(const std::vector<int> &nb_i) -> void {
    this->nb_i = nb_i;
}

inline auto ModNonbonded::getNonbondedJ() const -> const std::vector<int> & {
    return nb_j;
}

inline auto ModNonbonded::setNonbondedJ(const std::vector<int> &nb_j) -> void {
    this->nb_j = nb_j;
}

inline auto ModNonbonded::getSoluteSystem() const -> const OpenMM::System & {
    return *solute_system;
}

inline auto ModNonbonded::setSoluteSystem(
    std::unique_ptr<OpenMM::System> solute_system) -> void {
    this->solute_system = std::move(solute_system);
}

} // namespace Modify
