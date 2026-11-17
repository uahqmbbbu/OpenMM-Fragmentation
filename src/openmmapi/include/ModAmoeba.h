#pragma once

#include <memory>
#include <utility>
#include <vector>

#include <openmm/Force.h>
#include <openmm/System.h>

namespace OpenMM {
class Context;
}

namespace Modify {
class ModAmoebaImpl;

class ModAmoeba : public OpenMM::Force {
  public:
    ModAmoeba() = default;

    [[nodiscard]] auto createImpl() const -> OpenMM::ForceImpl * override;
    [[nodiscard]] auto usesPeriodicBoundaryConditions() const -> bool override {
        return false;
    }

    [[nodiscard]] auto getSoluteToFull() const -> const std::vector<int> &;
    auto setSoluteToFull(const std::vector<int> &solute_to_full) -> void;

    [[nodiscard]] auto getCutoff() const -> double;
    auto setCutoff(double cutoff) -> void;

    [[nodiscard]] auto getVdwCutoff() const -> double;
    auto setVdwCutoff(double vdw_cutoff) -> void;

    [[nodiscard]] auto getNonbondedI() const -> const std::vector<int> &;
    auto setNonbondedI(const std::vector<int> &nb_i) -> void;

    [[nodiscard]] auto getNonbondedJ() const -> const std::vector<int> &;
    auto setNonbondedJ(const std::vector<int> &nb_j) -> void;

    [[nodiscard]] auto getSoluteSystem() const -> const OpenMM::System &;
    auto setSoluteSystem(std::unique_ptr<OpenMM::System> solute_system) -> void;

    [[nodiscard]] auto getFullContext() const -> OpenMM::Context *;
    auto setFullContext(OpenMM::Context *full_context) -> void;

  private:
    std::vector<int> solute_to_full;
    double cutoff{0.0};
    double vdw_cutoff{0.0};
    std::vector<int> nb_i;
    std::vector<int> nb_j;
    std::unique_ptr<OpenMM::System> solute_system;
    OpenMM::Context *full_context{nullptr};
};

inline auto ModAmoeba::getSoluteToFull() const -> const std::vector<int> & {
    return solute_to_full;
}

inline auto ModAmoeba::setSoluteToFull(const std::vector<int> &solute_to_full)
    -> void {
    this->solute_to_full = solute_to_full;
}

inline auto ModAmoeba::getCutoff() const -> double { return cutoff; }

inline auto ModAmoeba::setCutoff(double cutoff) -> void {
    this->cutoff = cutoff;
}

inline auto ModAmoeba::getVdwCutoff() const -> double { return vdw_cutoff; }

inline auto ModAmoeba::setVdwCutoff(double vdw_cutoff) -> void {
    this->vdw_cutoff = vdw_cutoff;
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

inline auto ModAmoeba::getFullContext() const -> OpenMM::Context * {
    return full_context;
}

inline auto ModAmoeba::setFullContext(OpenMM::Context *full_context) -> void {
    this->full_context = full_context;
}

} // namespace Modify
