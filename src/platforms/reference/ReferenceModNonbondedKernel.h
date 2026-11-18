#pragma once

#include <string>
#include <utility>
#include <vector>

#include "ModNonbondedKernel.h"
#include "platforms/common/ModNonbondedSetup.h"

#include <openmm/Vec3.h>

namespace Modify {
// Amber 长程修正：在溶质片段间的非键对上计算库仑与 LJ。
// 计算形式按溶质 NonbondedForce 的 NonbondedMethod 选择，见 ModNonbondedSetup.h
class ReferenceModNonbondedKernel : public ModNonbondedKernel {
  public:
    ReferenceModNonbondedKernel(std::string name,
                                const OpenMM::Platform &platform)
        : ModNonbondedKernel(std::move(name), platform) {}

    auto initialize(const OpenMM::System &system, const ModNonbonded &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

    // 单项结果：F_i = force_scale * r_ij，F_j = -F_i，r_ij = r_i - r_j
    struct Term {
        double energy{0.0};
        double force_scale{0.0};
    };
    using CoulombFunction = Term (*)(double r2, double qq,
                                     const amber::Setup &setup);
    using VdwFunction = Term (*)(double r2, const amber::Pair &pair,
                                 const amber::Setup &setup);

  private:
    amber::Setup setup;
    CoulombFunction coulomb_function{nullptr};
    VdwFunction vdw_function{nullptr};

    std::vector<OpenMM::Vec3> solute_positions;
    std::vector<OpenMM::Vec3> forces;
};
} // namespace Modify
