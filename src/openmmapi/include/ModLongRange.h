#pragma once

#include <memory>
#include <vector>

#include <openmm/Context.h>
#include <openmm/Force.h>

namespace Modify {
class ModLongRangeImpl;

class ModLongRange : public OpenMM::Force {
  public:
    ModLongRange() = default;

    [[nodiscard]] auto createImpl() const -> OpenMM::ForceImpl * override;
    [[nodiscard]] auto usesPeriodicBoundaryConditions() const -> bool override {
        return false;
    }

    [[nodiscard]] auto getSoluteToFull() const -> const std::vector<int> &;
    auto setSoluteToFull(const std::vector<int> &solute_to_full) -> void;

    [[nodiscard]] auto getCutCoul() const -> double;
    auto setCutCoul(double cut_coul) -> void;

    [[nodiscard]] auto getCutVdwl() const -> double;
    auto setCutVdwl(double cut_vdwl) -> void;

    [[nodiscard]] auto getNonbondedI() const -> const std::vector<int> &;
    auto setNonbondedI(const std::vector<int> &nb_i) -> void;

    [[nodiscard]] auto getNonbondedJ() const -> const std::vector<int> &;
    auto setNonbondedJ(const std::vector<int> &nb_j) -> void;

    [[nodiscard]] auto getSoluteContext() const -> OpenMM::Context &;
    auto
    setSoluteContext(const std::shared_ptr<OpenMM::Context> &solute_context)
        -> void;

  private:
    std::vector<int> solute_to_full;
    double cut_coul{0.0};
    double cut_vdwl{0.0};
    std::vector<int> nb_i;
    std::vector<int> nb_j;
    std::shared_ptr<OpenMM::Context> solute_context;
};

inline auto ModLongRange::getSoluteToFull() const -> const std::vector<int> & {
    return solute_to_full;
}

inline auto
ModLongRange::setSoluteToFull(const std::vector<int> &solute_to_full) -> void {
    this->solute_to_full = solute_to_full;
}

inline auto ModLongRange::getCutCoul() const -> double { return cut_coul; }

inline auto ModLongRange::setCutCoul(double cut_coul) -> void {
    this->cut_coul = cut_coul;
}

inline auto ModLongRange::getCutVdwl() const -> double { return cut_vdwl; }

inline auto ModLongRange::setCutVdwl(double cut_vdwl) -> void {
    this->cut_vdwl = cut_vdwl;
}
inline auto ModLongRange::getNonbondedI() const -> const std::vector<int> & {
    return nb_i;
}

inline auto ModLongRange::setNonbondedI(const std::vector<int> &nb_i) -> void {
    this->nb_i = nb_i;
}

inline auto ModLongRange::getNonbondedJ() const -> const std::vector<int> & {
    return nb_j;
}

inline auto ModLongRange::setNonbondedJ(const std::vector<int> &nb_j) -> void {
    this->nb_j = nb_j;
}
inline auto ModLongRange::getSoluteContext() const -> OpenMM::Context & {
    return *solute_context;
}

inline auto ModLongRange::setSoluteContext(
    const std::shared_ptr<OpenMM::Context> &solute_context) -> void {
    this->solute_context = solute_context;
}

} // namespace Modify
