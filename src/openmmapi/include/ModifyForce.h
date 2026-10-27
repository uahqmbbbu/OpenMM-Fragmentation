#pragma once

#include <memory>
#include <utility>

#include <openmm/Context.h>
#include <openmm/Force.h>

namespace Modify {
class ModifyImpl;

class ModifyForce : public OpenMM::Force {
  public:
    ModifyForce(std::unique_ptr<OpenMM::Context> solute_context,
                std::vector<FragUnit> frags)
        : solute_context(std::move(solute_context)) {}

    [[nodiscard]] auto createImpl() const -> OpenMM::ForceImpl * override;
    [[nodiscard]] auto usesPeriodicBoundaryConditions() const -> bool override {
        return false;
    }

  private:
    std::unique_ptr<OpenMM::Context> solute_context;
};
} // namespace Modify
