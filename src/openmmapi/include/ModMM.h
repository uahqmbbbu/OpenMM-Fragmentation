#pragma once

#include <memory>
#include <vector>

#include <openmm/Context.h>
#include <openmm/Force.h>

namespace Modify {
class ModMMImpl;

class ModMM : public OpenMM::Force {
  public:
    ModMM() = default;

    [[nodiscard]] auto createImpl() const -> OpenMM::ForceImpl * override;
    [[nodiscard]] auto usesPeriodicBoundaryConditions() const -> bool override {
        return false;
    }

    [[nodiscard]] auto getSoluteToFull() const -> const std::vector<int> &;
    auto setSoluteToFull(const std::vector<int> &solute_to_full) -> void;

    [[nodiscard]] auto getSoluteContext() const -> OpenMM::Context &;
    auto
    setSoluteContext(const std::shared_ptr<OpenMM::Context> &solute_context)
        -> void;

  private:
    std::shared_ptr<OpenMM::Context> solute_context;
    std::vector<int> solute_to_full;
};

inline auto ModMM::getSoluteToFull() const -> const std::vector<int> & {
    return solute_to_full;
}

inline auto ModMM::setSoluteToFull(const std::vector<int> &solute_to_full)
    -> void {
    this->solute_to_full = solute_to_full;
}
inline auto ModMM::getSoluteContext() const -> OpenMM::Context & {
    return *solute_context;
}

inline auto
ModMM::setSoluteContext(const std::shared_ptr<OpenMM::Context> &solute_context)
    -> void {
    this->solute_context = solute_context;
}

} // namespace Modify
