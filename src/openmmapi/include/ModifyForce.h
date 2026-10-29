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
                std::unique_ptr<MLPipc::Channel> channel, double cut_coul = 0.0,
                double cut_vdwl = 0.0, std::vector<int> solute_to_full = {},
                std::vector<int> nb_i = {}, std::vector<int> nb_j = {})
        : solute_context(std::move(solute_context)),
          channel(std::move(channel)), cut_coul(cut_coul), cut_vdwl(cut_vdwl),
          solute_to_full(std::move(solute_to_full)), nb_i(std::move(nb_i)),
          nb_j(std::move(nb_j)) {}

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
    [[nodiscard]] auto getCutCoul() const -> double { return cut_coul; }
    [[nodiscard]] auto getCutVdwl() const -> double { return cut_vdwl; }
    [[nodiscard]] auto getSoluteToFull() const -> const std::vector<int> & {
        return solute_to_full;
    }
    [[nodiscard]] auto getNonbondedI() const -> const std::vector<int> & {
        return nb_i;
    }
    [[nodiscard]] auto getNonbondedJ() const -> const std::vector<int> & {
        return nb_j;
    }

  private:
    std::unique_ptr<OpenMM::Context> solute_context;
    std::unique_ptr<MLPipc::Channel> channel;
    double cut_coul;
    double cut_vdwl;
    std::vector<int> solute_to_full;
    std::vector<int> nb_i;
    std::vector<int> nb_j;
};
} // namespace Modify
