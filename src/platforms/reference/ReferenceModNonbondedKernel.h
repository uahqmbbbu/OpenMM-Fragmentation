#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ModNonbondedKernel.h"
#include "pair-types.h"

namespace OpenMM {
class NonbondedForce;
}

namespace Modify {
class ReferenceModNonbondedKernel : public ModNonbondedKernel {
  public:
    ReferenceModNonbondedKernel(std::string name,
                                const OpenMM::Platform &platform)
        : ModNonbondedKernel(std::move(name), platform) {}

    auto initialize(const OpenMM::System &system, const ModNonbonded &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    std::vector<int> solute_to_full;
    const OpenMM::System *solute_system{nullptr};
    double cutoff{0.0};
    double cutsq{0.0};

    int N{0};
    std::vector<OpenMM::Vec3> solute_positions;
    const OpenMM::NonbondedForce *nonbonded{nullptr};
    std::vector<int> nb_i;
    std::vector<int> nb_j;

    std::vector<double> nb_charge;
    std::vector<double> nb_sigma;
    std::vector<double> nb_epsilon;
    auto extractNonbondedParameters(const OpenMM::System &system) -> void;

    enum class NonbondedMethod : std::uint8_t {
        NoCutoff = 0,
        CutoffNonPeriodic = 1,
        CutoffPeriodic = 2,
        Ewald = 3,
        PME = 4,
        LJPME = 5
    };

    std::vector<double> qq;
    std::vector<double> lj1;
    std::vector<double> lj2;
    std::vector<double> lj3;
    std::vector<double> lj4;
    std::uint8_t amber_method{0};
    auto buildAmberMatrix() -> void;
    using AmberPairFunction = nonbonded::PairResult (*)(const nonbonded::Vec3 &,
                                                        double, double, double,
                                                        double, double, double);
    AmberPairFunction pair_function{nullptr};
    auto selectAmberPairFunction() -> AmberPairFunction;
    auto computeAmberNonbonded(const std::vector<OpenMM::Vec3> &positions)
        -> void;

    static auto ComputeCoulomb(const nonbonded::Vec3 &r_ij, double qq)
        -> nonbonded::PairResult;
    static auto ComputeCoulomb(const nonbonded::Vec3 &r_ij, double qq,
                               double cutsq) -> nonbonded::PairResult;
    static auto ComputeVdwl(const nonbonded::Vec3 &r_ij, double lj1, double lj2,
                            double lj3, double lj4) -> nonbonded::PairResult;
    static auto ComputeVdwl(const nonbonded::Vec3 &r_ij, double lj1, double lj2,
                            double lj3, double lj4, double cutsq)
        -> nonbonded::PairResult;
    static auto ComputePairAll(const nonbonded::Vec3 &r_ij, double qq,
                               double lj1, double lj2, double lj3, double lj4,
                               double cutsq) -> nonbonded::PairResult;
    static auto ComputePairCutoff(const nonbonded::Vec3 &r_ij, double qq,
                                  double lj1, double lj2, double lj3, double lj4,
                                  double cutsq) -> nonbonded::PairResult;
    static auto ComputePairEwaldPme(const nonbonded::Vec3 &r_ij, double qq,
                                    double lj1, double lj2, double lj3,
                                    double lj4, double cutsq)
        -> nonbonded::PairResult;

    double energy_nb{0.0};
    std::vector<OpenMM::Vec3> forces_nb;
};
} // namespace Modify
