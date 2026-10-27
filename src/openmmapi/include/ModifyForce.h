#pragma once

#include <openmm/Force.h>

namespace Modify {
class ModifyImpl;

class ModifyForce : public OpenMM::Force {
  public:
    [[nodiscard]] auto createImpl() const -> OpenMM::ForceImpl * override;
    [[nodiscard]] auto usesPeriodicBoundaryConditions() const -> bool override {
        return false;
    }
};
} // namespace Modify
