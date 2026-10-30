#pragma once

#include <string>
#include <utility>
#include <vector>

#include "ModAmoebaKernel.h"

namespace OpenMM {
class AmoebaMultipoleForce;
class AmoebaVdwForce;
} // namespace OpenMM

namespace Modify {
class ReferenceModAmoebaKernel : public ModAmoebaKernel {
  public:
    ReferenceModAmoebaKernel(std::string name,
                             const OpenMM::Platform &platform)
        : ModAmoebaKernel(std::move(name), platform) {}

    auto initialize(const OpenMM::System &system, const ModAmoeba &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    std::vector<int> solute_to_full;
    const OpenMM::System *solute_system{nullptr};
    double cut_coul{0.0};
    double cut_vdwl{0.0};
    double cutsq_coul{0.0};
    double cutsq_vdwl{0.0};

    int N{0};
    std::vector<OpenMM::Vec3> solute_positions;
    const OpenMM::AmoebaMultipoleForce *amoeba_multipole{nullptr};
    const OpenMM::AmoebaVdwForce *amoeba_vdw{nullptr};
    std::vector<int> nb_i;
    std::vector<int> nb_j;

    std::vector<double> nb_charge;
    std::vector<std::vector<double>> nb_dipole;
    std::vector<std::vector<double>> nb_quadrupole;
    std::vector<double> nb_sigma;
    std::vector<double> nb_epsilon;
    auto extractNonbondedParameters(const OpenMM::System &system) -> void;
    auto extractAmoebaParameters(const OpenMM::AmoebaMultipoleForce &multipole,
                                 const OpenMM::AmoebaVdwForce &vdw) -> void;
    auto computeAmoebaNonbonded(const std::vector<OpenMM::Vec3> &positions)
        -> void;

    double energy_nb{0.0};
    std::vector<OpenMM::Vec3> forces_nb;
};
} // namespace Modify
