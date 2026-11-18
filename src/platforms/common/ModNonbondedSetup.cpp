#include "ModNonbondedSetup.h"
#include "unit.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <string>
#include <utility>

#include <openmm/NonbondedForce.h>
#include <openmm/OpenMMException.h>

namespace {
using OpenMM::NonbondedForce;

auto FindNonbonded(const OpenMM::System &system) -> const NonbondedForce & {
    for (int i = 0; i < system.getNumForces(); ++i) {
        if (const auto *force =
                dynamic_cast<const NonbondedForce *>(&system.getForce(i))) {
            return *force;
        }
    }
    throw OpenMM::OpenMMException(
        "ModNonbonded: no NonbondedForce found in solute System");
}

// 按 NonbondedMethod 选择库仑与 LJ 的计算形式，与 OpenMM 对真实原子对的
// 处理一致；Ewald/PME 的倒空间与周期像不属于原子对，不在这里计算
auto SelectKinds(Modify::amber::Setup &setup, const NonbondedForce &nb)
    -> void {
    using Modify::amber::CoulombKind;
    using Modify::amber::VdwKind;
    switch (nb.getNonbondedMethod()) {
    case NonbondedForce::NoCutoff:
        setup.coulomb = CoulombKind::Plain;
        setup.vdw = VdwKind::Plain;
        return;
    case NonbondedForce::CutoffNonPeriodic:
    case NonbondedForce::CutoffPeriodic:
        setup.coulomb = CoulombKind::ReactionField;
        setup.vdw = VdwKind::Cutoff;
        return;
    case NonbondedForce::Ewald:
    case NonbondedForce::PME:
        setup.coulomb = CoulombKind::Plain;
        setup.vdw = VdwKind::Cutoff;
        return;
    case NonbondedForce::LJPME:
        // 色散同样由 PME 处理，截断内外都保留完整 LJ（近似）
        setup.coulomb = CoulombKind::Plain;
        setup.vdw = VdwKind::Plain;
        return;
    }
    throw OpenMM::OpenMMException(
        "ModNonbonded: unknown NonbondedForce nonbonded method");
}

auto LoadCutoff(Modify::amber::Setup &setup, const NonbondedForce &nb) -> void {
    using Modify::amber::CoulombKind;
    using Modify::amber::VdwKind;
    const bool uses_cutoff = setup.vdw == VdwKind::Cutoff ||
                             setup.coulomb == CoulombKind::ReactionField;
    if (!uses_cutoff) { return; }

    setup.cutoff = nb.getCutoffDistance();
    if (setup.cutoff <= 0.0) {
        throw OpenMM::OpenMMException("ModNonbonded: cutoff must be positive");
    }
    setup.cutoff_sq = setup.cutoff * setup.cutoff;

    if (setup.vdw == VdwKind::Cutoff && nb.getUseSwitchingFunction()) {
        setup.use_switch = true;
        setup.switch_distance = nb.getSwitchingDistance();
        if (setup.switch_distance < 0.0 ||
            setup.switch_distance >= setup.cutoff) {
            throw OpenMM::OpenMMException(
                "ModNonbonded: switching distance must be in [0, cutoff)");
        }
    }

    if (setup.coulomb == CoulombKind::ReactionField) {
        // 与 OpenMM ReferenceLJCoulombIxn 相同的 reaction field 系数
        const double eps = nb.getReactionFieldDielectric();
        const double rc = setup.cutoff;
        setup.krf = (1.0 / (rc * rc * rc)) * (eps - 1.0) / (2.0 * eps + 1.0);
        setup.crf = (1.0 / rc) * (3.0 * eps) / (2.0 * eps + 1.0);
    }
}

auto BuildPairs(Modify::amber::Setup &setup, const NonbondedForce &nb,
                const Modify::ModNonbonded &force) -> void {
    const int N = setup.N;
    if (nb.getNumParticles() != N) {
        throw OpenMM::OpenMMException(
            "ModNonbonded: NonbondedForce particle count does not match "
            "solute System");
    }
    std::vector<double> charge(N), sigma(N), epsilon(N);
    for (int i = 0; i < N; ++i) {
        nb.getParticleParameters(i, charge[i], sigma[i], epsilon[i]);
    }

    // exception 对的参数不服从组合规则，不能当作普通非键对计算
    std::set<std::pair<int, int>> exceptions;
    for (int k = 0; k < nb.getNumExceptions(); ++k) {
        int p1, p2;
        double qq, s, e;
        nb.getExceptionParameters(k, p1, p2, qq, s, e);
        exceptions.insert(std::minmax(p1, p2));
    }

    const auto &nb_i = force.getNonbondedI();
    const auto &nb_j = force.getNonbondedJ();
    if (nb_i.size() != nb_j.size()) {
        throw OpenMM::OpenMMException(
            "ModNonbonded: nonbonded pair lists differ in length");
    }
    setup.pairs.resize(nb_i.size());
    for (std::size_t k = 0; k < nb_i.size(); ++k) {
        const int i = nb_i[k];
        const int j = nb_j[k];
        if (i < 0 || j < 0 || i >= N || j >= N) {
            throw OpenMM::OpenMMException(
                "ModNonbonded: nonbonded pair index is out of range");
        }
        if (i == j) {
            throw OpenMM::OpenMMException(
                "ModNonbonded: nonbonded pair index cannot be the same");
        }
        if (exceptions.contains(std::minmax(i, j))) {
            throw OpenMM::OpenMMException(
                "ModNonbonded: nonbonded pair " + std::to_string(i) + ", " +
                std::to_string(j) + " is a NonbondedForce exception");
        }

        const double eps_ij = std::sqrt(epsilon[i] * epsilon[j]);
        const double sigma_ij = 0.5 * (sigma[i] + sigma[j]);
        const double sigma2 = sigma_ij * sigma_ij;
        const double sigma6 = sigma2 * sigma2 * sigma2;
        const double sigma12 = sigma6 * sigma6;
        setup.pairs[k] = {.i = i,
                          .j = j,
                          .qq = charge[i] * charge[j] * unit::INV_4PI_EPSILON0,
                          .lj1 = 48.0 * eps_ij * sigma12,
                          .lj2 = 24.0 * eps_ij * sigma6,
                          .lj3 = 4.0 * eps_ij * sigma12,
                          .lj4 = 4.0 * eps_ij * sigma6};
    }
}
} // namespace

auto Modify::amber::LoadSetup(const OpenMM::System &system,
                              const ModNonbonded &force) -> Setup {
    Setup setup;
    setup.solute_to_full = force.getSoluteToFull();
    const auto &solute_system = force.getSoluteSystem();
    setup.N = solute_system.getNumParticles();
    if (static_cast<int>(setup.solute_to_full.size()) != setup.N) {
        throw OpenMM::OpenMMException(
            "ModNonbonded: solute mapping does not match solute System");
    }
    for (const int full_index : setup.solute_to_full) {
        if (full_index < 0 || full_index >= system.getNumParticles()) {
            throw OpenMM::OpenMMException(
                "ModNonbonded: solute-to-full index is out of range");
        }
    }

    const auto &nb = FindNonbonded(solute_system);
    SelectKinds(setup, nb);
    LoadCutoff(setup, nb);
    BuildPairs(setup, nb, force);
    return setup;
}
