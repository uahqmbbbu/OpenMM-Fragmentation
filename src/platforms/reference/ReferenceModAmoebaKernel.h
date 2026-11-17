#pragma once

#include <array>
#include <string>
#include <utility>
#include <vector>

#include "ModAmoebaKernel.h"

#include <openmm/Vec3.h>

namespace OpenMM {
class AmoebaMultipoleForce;
class AmoebaVdwForce;
} // namespace OpenMM

namespace Modify {
class ReferenceModAmoebaKernel : public ModAmoebaKernel {
  public:
    ReferenceModAmoebaKernel(std::string name, const OpenMM::Platform &platform)
        : ModAmoebaKernel(std::move(name), platform) {}

    auto initialize(const OpenMM::System &system, const ModAmoeba &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    struct Multipole {
        double charge{0.0};
        std::array<double, 3> dipole{};
        std::array<double, 9> quadrupole{};
    };

    struct MultipoleFrame {
        Multipole local;
        int axis_type{5};
        int atom_z{-1};
        int atom_x{-1};
        int atom_y{-1};
    };

    struct LabMultipole {
        OpenMM::Vec3 position{};
        double charge{0.0};
        std::array<double, 3> dipole{};
        std::array<double, 9> quadrupole{};
        double thole{0.0};
        double damping_factor{0.0};
    };

    struct MultipolePairResult {
        double energy{0.0};
        OpenMM::Vec3 force_i{};
        OpenMM::Vec3 force_j{};
        OpenMM::Vec3 torque_i{};
        OpenMM::Vec3 torque_j{};
    };

    const ModAmoeba *owner{nullptr};
    std::vector<int> solute_to_full;
    const OpenMM::System *solute_system{nullptr};
    double cut_coul{0.0};
    double cut_vdwl{0.0};
    double cutsq_vdwl{0.0};

    int N{0};
    std::vector<OpenMM::Vec3> solute_positions;
    std::vector<OpenMM::Vec3> full_dipoles;
    std::vector<OpenMM::Vec3> solute_dipoles;
    const OpenMM::AmoebaMultipoleForce *full_multipole{nullptr};
    const OpenMM::AmoebaMultipoleForce *solute_multipole{nullptr};
    const OpenMM::AmoebaVdwForce *amoeba_vdw{nullptr};
    std::vector<int> nb_i;
    std::vector<int> nb_j;

    std::vector<MultipoleFrame> frames;
    std::vector<LabMultipole> lab_multipoles;
    std::vector<OpenMM::Vec3> torques;
    std::vector<double> nb_thole;
    std::vector<double> nb_damping;

    std::vector<int> vdw_parent;
    std::vector<double> vdw_reduction;
    std::vector<OpenMM::Vec3> vdw_positions;
    std::vector<double> pair_sigma;
    std::vector<double> pair_epsilon;

    auto extractNonbondedParameters(const OpenMM::System &system) -> void;
    auto computeAmoebaNonbonded(const std::vector<OpenMM::Vec3> &positions)
        -> void;
    auto toLabFrame(const MultipoleFrame &frame, int particle,
                    const std::vector<OpenMM::Vec3> &positions) const
        -> Multipole;
    auto addTorqueToForces(const MultipoleFrame &frame, int particle,
                           const std::vector<OpenMM::Vec3> &positions,
                           const OpenMM::Vec3 &torque,
                           std::vector<OpenMM::Vec3> &forces) const -> void;
    auto computeMultipolePair(const LabMultipole &i, const LabMultipole &j,
                              const OpenMM::Vec3 &induced_i,
                              const OpenMM::Vec3 &induced_j,
                              double coupling) const -> MultipolePairResult;

    double energy_nb{0.0};
    std::vector<OpenMM::Vec3> forces_nb;
};
} // namespace Modify
