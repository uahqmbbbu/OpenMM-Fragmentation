#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ModLongRangeKernel.h"
#include "nonbonded/types.h"

namespace OpenMM {
class AmoebaMultipoleForce;
class AmoebaVdwForce;
class NonbondedForce;
} // namespace OpenMM

namespace Modify {
class ReferenceModLongRangeKernel : public ModLongRangeKernel {
  public:
    ReferenceModLongRangeKernel(std::string name,
                                const OpenMM::Platform &platform)
        : ModLongRangeKernel(std::move(name), platform) {}

    auto initialize(const OpenMM::System &system, const ModLongRange &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    OpenMM::Context *solute_context{nullptr};
    int N{0};
    double cut_coul{0.0};
    double cut_vdwl{0.0};
    double cutsq_coul{0.0};
    double cutsq_vdwl{0.0};
    std::vector<int> solute_to_full;

    bool use_amoeba{false};
    const OpenMM::NonbondedForce *amber_nonbonded{nullptr};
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
    auto extractAmberParameters(const OpenMM::NonbondedForce &nonbonded)
        -> void;
    auto extractAmoebaParameters(const OpenMM::AmoebaMultipoleForce &multipole,
                                 const OpenMM::AmoebaVdwForce &vdw) -> void;

    using NonbondedFunction =
        void (ReferenceModLongRangeKernel::*)(const std::vector<OpenMM::Vec3> &);
    NonbondedFunction nonbonded_function{nullptr};
    auto computeAmberNonbonded(const std::vector<OpenMM::Vec3> &positions)
        -> void;
    auto computeAmoebaNonbonded(const std::vector<OpenMM::Vec3> &positions)
        -> void;

    std::vector<double> qq;
    std::vector<double> lj1;
    std::vector<double> lj2;
    std::vector<double> lj3;
    std::vector<double> lj4;
    std::uint8_t amber_method{0};
    auto buildAmberMatrix() -> void;
    using AmberPairFunction = nonbonded::PairResult (*)(const nonbonded::Vec3 &,
                                                        double, double, double,
                                                        double, double, double,
                                                        double);
    AmberPairFunction amber_pair_function{nullptr};
    auto selectAmberPairFunction() -> AmberPairFunction;

    std::vector<OpenMM::Vec3> ind_dipoles;
    std::vector<OpenMM::Vec3> solute_positions;
    double energy_nb{0.0};
    std::vector<OpenMM::Vec3> forces_nb;
};
} // namespace Modify
