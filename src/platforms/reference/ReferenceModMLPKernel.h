#pragma once

#include <string>
#include <utility>
#include <vector>

#include "ModMLPKernel.h"
#include "ipc/shm_channel.h"

#include <openmm/Vec3.h>

namespace Modify {
class ReferenceModMLPKernel : public ModMLPKernel {
  public:
    ReferenceModMLPKernel(std::string name, const OpenMM::Platform &platform)
        : ModMLPKernel(std::move(name), platform) {}

    auto initialize(const OpenMM::System &system, const ModMLP &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    std::vector<int> solute_to_full;
    MLPipc::Channel *channel{nullptr};
    long timeout_ms{300000};

    int N{0};
    std::vector<OpenMM::Vec3> solute_positions;
};
} // namespace Modify
