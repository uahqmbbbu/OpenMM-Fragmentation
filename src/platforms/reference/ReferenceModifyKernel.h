#pragma once

#include <utility>
#include <vector>

#include "ModifyKernel.h"
#include "ipc/shm_channel.h"

namespace Modify {
class ReferenceModifyKernel : public ModifyKernel {
  public:
    ReferenceModifyKernel(std::string name, const OpenMM::Platform &platform)
        : ModifyKernel(std::move(name), platform) {}

    auto initialize(const OpenMM::System &system, const ModifyForce &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    OpenMM::Context *solute_context{nullptr};
    MLPipc::Channel *channel{nullptr};
    long timeout_ms{300000};

    double energy_amoeba{0.0};
    std::vector<OpenMM::Vec3> forces_amoeba;
    bool use_amoeba;
    std::vector<double> ind_dipoles;

    std::vector<double> current_pos;
};
} // namespace Modify
