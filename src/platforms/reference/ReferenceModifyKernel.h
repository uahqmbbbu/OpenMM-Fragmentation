#pragma once

#include <utility>
#include <vector>

#include "ModifyKernel.h"
#include "ipc/shm_channel.h"

namespace OpenMM {
class AmoebaMultipoleForce;
class AmoebaVdwForce;
class NonbondedForce;
}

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

    std::vector<double> current_pos;

    // QM区MM项
    double energy_mm{0.0};
    std::vector<OpenMM::Vec3> forces_mm;

    // MLP项
    double energy_mlp{0.0};
    std::vector<OpenMM::Vec3> forces_mlp;

    // 长程项
    double energy_nb{0.0};
    std::vector<OpenMM::Vec3> forces_nb;

    // 长程项参数
    std::vector<int> nb_i;
    std::vector<int> nb_j;
    std::vector<double> nb_charge;
    std::vector<std::vector<double>> nb_dipole;
    std::vector<std::vector<double>> nb_quadrupole;
    std::vector<double> nb_sigma;
    std::vector<double> nb_epsilon;

    auto extractNonbondedParameters(const OpenMM::System &system) -> void;
    auto extractAmberParameters(const OpenMM::NonbondedForce &nonbonded)
        -> void;
    auto extractAmoebaParameters(
        const OpenMM::AmoebaMultipoleForce &multipole,
        const OpenMM::AmoebaVdwForce &vdw) -> void;

    bool use_amoeba{false};
    OpenMM::AmoebaMultipoleForce *amoeba_multipole{nullptr};
    std::vector<OpenMM::Vec3> ind_dipoles;
};
} // namespace Modify
