#pragma once

#include <memory>
#include <utility>

#include "ipc/shm_channel.h"

#include <openmm/Context.h>
#include <openmm/Force.h>

namespace Modify {
class ModifyImpl;

class ModifyForce : public OpenMM::Force {
  public:
    ModifyForce(std::unique_ptr<OpenMM::Context> solute_context,
                std::unique_ptr<MLPipc::Channel> channel)
        : solute_context(std::move(solute_context)),
          channel(std::move(channel)) {}

    [[nodiscard]] auto createImpl() const -> OpenMM::ForceImpl * override;
    [[nodiscard]] auto usesPeriodicBoundaryConditions() const -> bool override {
        return false;
    }

    [[nodiscard]] auto getSoluteContext() const -> OpenMM::Context & {
        return *solute_context;
    }
    [[nodiscard]] auto getChannel() const -> MLPipc::Channel & {
        return *channel;
    }

  private:
    std::unique_ptr<OpenMM::Context> solute_context;
    std::unique_ptr<MLPipc::Channel> channel;
};
} // namespace Modify
