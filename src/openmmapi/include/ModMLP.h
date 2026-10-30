#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "ipc/shm_channel.h"

#include <openmm/Force.h>

namespace Modify {
class ModMLPImpl;

class ModMLP : public OpenMM::Force {
  public:
    ModMLP() = default;

    [[nodiscard]] auto createImpl() const -> OpenMM::ForceImpl * override;
    [[nodiscard]] auto usesPeriodicBoundaryConditions() const -> bool override {
        return false;
    }

    [[nodiscard]] auto getSoluteToFull() const -> const std::vector<int> &;
    auto setSoluteToFull(const std::vector<int> &solute_to_full) -> void;

    [[nodiscard]] auto getChannel() const -> MLPipc::Channel &;
    auto setChannel(std::unique_ptr<MLPipc::Channel> channel) -> void;

  private:
    std::unique_ptr<MLPipc::Channel> channel;
    std::vector<int> solute_to_full;
};

inline auto ModMLP::getSoluteToFull() const -> const std::vector<int> & {
    return solute_to_full;
}

inline auto ModMLP::setSoluteToFull(const std::vector<int> &solute_to_full)
    -> void {
    this->solute_to_full = solute_to_full;
}

inline auto ModMLP::getChannel() const -> MLPipc::Channel & { return *channel; }

inline auto ModMLP::setChannel(std::unique_ptr<MLPipc::Channel> channel)
    -> void {
    this->channel = std::move(channel);
}
} // namespace Modify
