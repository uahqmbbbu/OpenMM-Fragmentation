#include "ModAmoebaSetup.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/OpenMMException.h>
#include <openmm/internal/AmoebaVdwForceImpl.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

namespace {
// 新版 OpenMM 的 AmoebaVdwForce::getParticleParameters 末尾多了 scaleFactor
// 参数；按重载优先级（int 优于 long）自动选择可用的签名。
template <typename... Args>
auto GetVdwParticleParameters(const OpenMM::AmoebaVdwForce &vdw, int,
                              Args &...args)
    -> decltype(vdw.getParticleParameters(args..., std::declval<double &>()),
                void()) {
    double scale_factor;
    vdw.getParticleParameters(args..., scale_factor);
}

template <typename... Args>
void GetVdwParticleParameters(const OpenMM::AmoebaVdwForce &vdw, long,
                              Args &...args) {
    vdw.getParticleParameters(args...);
}

// 按 AmoebaMultipoleForceImpl::initialize 的规则检查坐标轴原子：
// 坐标系所需的原子必须给出，给出的原子必须在 solute 范围内
auto CheckAxisAtoms(const Modify::amoeba::MultipoleSite &site, int particle,
                    int N) -> void {
    using M = OpenMM::AmoebaMultipoleForce;
    const auto fail = [particle](const char *what) {
        throw OpenMM::OpenMMException("ModAmoeba: invalid " +
                                      std::string(what) + " for multipole " +
                                      std::to_string(particle));
    };
    if (site.axis_type < M::ZThenX || site.axis_type > M::NoAxisType) {
        fail("axis type");
    }
    const auto check = [&](int atom, bool required, const char *what) {
        if (atom >= N || atom < -1 || (required && atom < 0)) { fail(what); }
    };
    const bool has_z = site.axis_type != M::NoAxisType;
    const bool has_x = has_z && site.axis_type != M::ZOnly;
    const bool has_y =
        site.axis_type == M::ZBisect || site.axis_type == M::ThreeFold;
    check(site.atom_z, has_z, "z-axis atom");
    check(site.atom_x, has_x, "x-axis atom");
    check(site.atom_y, has_y, "y-axis atom");
}

auto LoadVdwSettings(Modify::amoeba::VdwSettings &settings,
                     const OpenMM::AmoebaVdwForce &vdw) -> void {
    using Modify::amoeba::VdwKind;
    using Modify::amoeba::VdwPotential;
    using V = OpenMM::AmoebaVdwForce;
    switch (vdw.getPotentialFunction()) {
    case V::Buffered147:
        settings.potential = VdwPotential::Buffered147;
        break;
    case V::LennardJones:
        settings.potential = VdwPotential::LennardJones;
        break;
    default:
        throw OpenMM::OpenMMException(
            "ModAmoeba: unsupported vdW potential function");
    }

    switch (vdw.getNonbondedMethod()) {
    case V::NoCutoff:
        settings.kind = VdwKind::Plain;
        return;
    case V::CutoffPeriodic:
        settings.kind = VdwKind::Taper;
        break;
    default:
        throw OpenMM::OpenMMException(
            "ModAmoeba: unsupported vdW nonbonded method");
    }

    // AmoebaReferenceVdwForce::setTaperCoefficients，taper 起点为 0.9 cutoff
    const double cutoff = vdw.getCutoffDistance();
    if (cutoff <= 0.0) {
        throw OpenMM::OpenMMException("ModAmoeba: vdW cutoff must be positive");
    }
    settings.cutoff = cutoff;
    settings.cutoff_sq = cutoff * cutoff;
    settings.taper_cutoff = 0.9 * cutoff;
    const double width = settings.taper_cutoff - cutoff;
    settings.c3 = 10.0 / std::pow(width, 3.0);
    settings.c4 = 15.0 / std::pow(width, 4.0);
    settings.c5 = 6.0 / std::pow(width, 5.0);
}

auto ExtractParameters(Modify::amoeba::Setup &setup,
                       const OpenMM::System &solute_system,
                       const Modify::ModAmoeba &force) -> void {
    using namespace Modify::amoeba;
    const int N = setup.N;
    const auto *multipole =
        FindForce<OpenMM::AmoebaMultipoleForce>(solute_system);
    const auto *vdw = FindForce<OpenMM::AmoebaVdwForce>(solute_system);
    if (multipole == nullptr || vdw == nullptr) {
        throw OpenMM::OpenMMException("ModAmoeba: Multipole and Vdw forces are "
                                      "required in solute Context");
    }
    if (multipole->getNumMultipoles() != N || vdw->getNumParticles() != N) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: AMOEBA particle counts do not match solute Context");
    }
    LoadVdwSettings(setup.vdw, *vdw);
    if (vdw->getAlchemicalMethod() != OpenMM::AmoebaVdwForce::None) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: alchemical vdW is not supported");
    }

    auto &multipole_sites = setup.multipole_sites;
    auto &vdw_sites = setup.vdw_sites;
    multipole_sites.resize(N);
    vdw_sites.resize(N);
    for (int i = 0; i < N; ++i) {
        auto &site = multipole_sites[i];
        double polarity;
        std::vector<double> dipole;
        std::vector<double> quadrupole;
        multipole->getMultipoleParameters(
            i, site.local.charge, dipole, quadrupole, site.axis_type,
            site.atom_z, site.atom_x, site.atom_y, site.thole,
            site.damping_factor, polarity);
        CheckAxisAtoms(site, i, N);
        std::ranges::copy(dipole, site.local.dipole.begin());
        std::ranges::copy(quadrupole, site.local.quadrupole.begin());

        auto &vdw_site = vdw_sites[i];
        double sigma, epsilon;
        bool is_alchemical;
        int type_index;
        GetVdwParticleParameters(*vdw, 0, i, vdw_site.parent, sigma, epsilon,
                                 vdw_site.reduction, is_alchemical, type_index);
        if (is_alchemical) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: alchemical vdW is not supported");
        }
        if (vdw_site.parent < 0 || vdw_site.parent >= N) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: vdW parent index is out of range");
        }
    }

    // 按组合规则生成类型对的 sigma/epsilon，vdw_type 返回每个粒子的类型下标
    std::vector<int> vdw_type;
    std::vector<std::vector<double>> sigma_matrix;
    std::vector<std::vector<double>> epsilon_matrix;
    OpenMM::AmoebaVdwForceImpl::createParameterMatrix(
        *vdw, vdw_type, sigma_matrix, epsilon_matrix);

    const auto &nb_i = force.getNonbondedI();
    const auto &nb_j = force.getNonbondedJ();
    if (nb_i.size() != nb_j.size()) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: nonbonded pair lists differ in length");
    }
    auto &pairs = setup.pairs;
    pairs.resize(nb_i.size());
    for (std::size_t k = 0; k < nb_i.size(); ++k) {
        const int i = nb_i[k];
        const int j = nb_j[k];
        if (i < 0 || j < 0 || i >= N || j >= N || i == j) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: invalid nonbonded pair index");
        }
        pairs[k] = {.i = i,
                    .j = j,
                    .sigma = sigma_matrix[vdw_type[i]][vdw_type[j]],
                    .epsilon = epsilon_matrix[vdw_type[i]][vdw_type[j]]};
    }
}
} // namespace

auto Modify::amoeba::LoadSetup(const OpenMM::System &system,
                               const ModAmoeba &force) -> Setup {
    Setup setup;
    setup.solute_to_full = force.getSoluteToFull();

    // 溶质 Context 是唯一的参数来源：-E_sol、-F_sol、诱导偶极 mu_sol，以及
    // E_LR 所用的多极矩、坐标轴与 vdW 参数都取自它，两者不会不一致
    setup.solute_context = &force.getSoluteContext();
    const auto &solute_system = setup.solute_context->getSystem();

    setup.N = solute_system.getNumParticles();
    if (static_cast<int>(setup.solute_to_full.size()) != setup.N) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: solute mapping does not match solute Context");
    }
    for (const int full_index : setup.solute_to_full) {
        if (full_index < 0 || full_index >= system.getNumParticles()) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: solute-to-full index is out of range");
        }
    }

    // getInducedDipoles() 是非 const 接口，但只读取 Context 中的结果
    const auto *solute_multipole =
        FindForce<OpenMM::AmoebaMultipoleForce>(solute_system);
    if (solute_multipole == nullptr) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: no AmoebaMultipoleForce found in solute Context");
    }
    if (solute_multipole->getPolarizationType() !=
        OpenMM::AmoebaMultipoleForce::Mutual) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: solute Context must use mutual polarization");
    }
    // PME 溶质会把溶质与自身周期像的静电一并扣除，而 E_LR 不截断、非周期，
    // -E_sol + E_LR 不再对消。--no-long-range 只做扣除时同样错误，故无条件拒绝
    if (solute_multipole->getNonbondedMethod() !=
        OpenMM::AmoebaMultipoleForce::NoCutoff) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: solute Context multipole must use NoCutoff");
    }
    setup.solute_multipole =
        const_cast<OpenMM::AmoebaMultipoleForce *>(solute_multipole);

    ExtractParameters(setup, solute_system, force);
    return setup;
}
