#include "ModAmoebaSetup.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/OpenMMException.h>
#include <openmm/internal/AmoebaVdwForceImpl.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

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

// E_LR 的 vdW 不截断、非周期，溶质 Context 的 vdW 也须为 NoCutoff，否则
// E_sol 含周期像与截断，-E_sol + E_LR 不再对消
auto LoadVdwPotential(const OpenMM::AmoebaVdwForce &vdw)
    -> Modify::amoeba::VdwPotential {
    using Modify::amoeba::VdwPotential;
    using V = OpenMM::AmoebaVdwForce;
    if (vdw.getNonbondedMethod() != V::NoCutoff) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: solute Context vdW must use NoCutoff");
    }
    switch (vdw.getPotentialFunction()) {
    case V::Buffered147:
        return VdwPotential::Buffered147;
    case V::LennardJones:
        return VdwPotential::LennardJones;
    default:
        throw OpenMM::OpenMMException(
            "ModAmoeba: unsupported vdW potential function");
    }
}

// 溶质 AMOEBA 的共价关系，用于检查 S 中的原子对并确定其 mscale。
// OpenMM 的缩放：m scale 对 1-2/1-3/1-4/1-5 为 0/0/0.4/0.8；p scale 对 1-2、
// 1-3 为 0，对 1-4 为 1（同一极化组内 0.5），对 1-5 为 1；d scale 只对同一
// 极化组（PolarizationCovalent11）为 0；u scale 恒为 1。ComputeMultipolePair
// 只支持缩放永久–永久项，因此 S 中只允许出现 1-5（mscale = MSCALE_15）与
// 极化组 1-2/1-3/1-4 的原子对（各 scale 均为 1）
class CovalentLookup {
  public:
    CovalentLookup(const OpenMM::AmoebaMultipoleForce &multipole, int N)
        : covalent_(N) {
        using M = OpenMM::AmoebaMultipoleForce;
        constexpr M::CovalentType kChecked[] = {
            M::Covalent12, M::Covalent13, M::Covalent14, M::Covalent15,
            M::PolarizationCovalent11};
        std::vector<int> atoms;
        for (int i = 0; i < N; ++i) {
            for (const auto type : kChecked) {
                multipole.getCovalentMap(i, type, atoms);
                for (const int j : atoms) { covalent_[i].push_back({j, type}); }
            }
        }
    }

    // 原子对 (i, j) 的 mscale；不允许出现在 S 中的原子对报错
    [[nodiscard]] auto MScale(int i, int j) const -> double {
        using M = OpenMM::AmoebaMultipoleForce;
        double mscale = 1.0;
        for (const auto &[atom, type] : covalent_[i]) {
            if (atom != j) { continue; }
            switch (type) {
            case M::Covalent15:
                mscale = Modify::amoeba::MSCALE_15;
                break;
            case M::PolarizationCovalent11:
                Reject(i, j, "in the same polarization group");
                break;
            default:
                Reject(i, j, "a 1-2, 1-3 or 1-4 covalent pair");
            }
        }
        return mscale;
    }

  private:
    [[noreturn]] static auto Reject(int i, int j, const char *what) -> void {
        throw OpenMM::OpenMMException(
            "ModAmoeba: nonbonded pair (" + std::to_string(i) + ", " +
            std::to_string(j) + ") is " + what +
            " in the solute Context; such pairs must stay inside a fragment");
    }

    struct Entry {
        int atom;
        OpenMM::AmoebaMultipoleForce::CovalentType type;
    };
    std::vector<std::vector<Entry>> covalent_;
};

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
    setup.vdw_potential = LoadVdwPotential(*vdw);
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
        std::vector<double> dipole;
        std::vector<double> quadrupole;
        multipole->getMultipoleParameters(
            i, site.local.charge, dipole, quadrupole, site.axis_type,
            site.atom_z, site.atom_x, site.atom_y, site.thole,
            site.damping_factor, site.polarity);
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
    const CovalentLookup covalent(*multipole, N);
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
                    .epsilon = epsilon_matrix[vdw_type[i]][vdw_type[j]],
                    .mscale = covalent.MScale(i, j)};
    }
}
} // namespace

auto Modify::amoeba::LoadSetup(const OpenMM::System &system,
                               const ModAmoeba &force) -> Setup {
    Setup setup;
    setup.solute_to_full = force.getSoluteToFull();

    // 溶质 Context 是唯一的参数来源：-E_sol、-F_sol，以及 E_LR 所用的多极矩、
    // 极化率、坐标轴与 vdW 参数都取自它，两者不会不一致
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

    const auto *solute_multipole =
        FindForce<OpenMM::AmoebaMultipoleForce>(solute_system);
    if (solute_multipole == nullptr) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: no AmoebaMultipoleForce found in solute Context");
    }
    // PME 溶质会把溶质与自身周期像的静电一并扣除，而 E_LR 不截断、非周期，
    // -E_sol + E_LR 不再对消。--no-long-range 只做扣除时同样错误，故无条件拒绝
    if (solute_multipole->getNonbondedMethod() !=
        OpenMM::AmoebaMultipoleForce::NoCutoff) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: solute Context multipole must use NoCutoff");
    }

    // E_LR 的诱导偶极自行求出（S 上的永久场、完整溶质的偶极耦合），不读溶质
    // Context 的诱导偶极；求法与 SCF 精度跟随溶质的极化设置，S 取全部原子对时
    // E_LR 与 E_sol 严格对消。Extrapolated 没有对应的极化泛函，有原子对时拒绝
    // （无原子对即只做扣除）
    using M = OpenMM::AmoebaMultipoleForce;
    switch (solute_multipole->getPolarizationType()) {
    case M::Direct:
        setup.polarization.mutual = false;
        break;
    case M::Mutual:
        setup.polarization.mutual = true;
        break;
    default:
        if (!force.getNonbondedI().empty()) {
            throw OpenMM::OpenMMException("ModAmoeba: solute Context "
                                          "polarization must be Direct or "
                                          "Mutual");
        }
    }
    setup.polarization.target_epsilon =
        solute_multipole->getMutualInducedTargetEpsilon();
    setup.polarization.max_iterations =
        solute_multipole->getMutualInducedMaxIterations();

    ExtractParameters(setup, solute_system, force);
    // 多极与 vdW 之外的 Force 也不得使用周期边界：SetSoluteContextPositions
    // 会给周期溶质同步 full 的盒子，溶质须与 full 的周期像完全无关
    if (solute_system.usesPeriodicBoundaryConditions()) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: solute Context must be non-periodic");
    }
    return setup;
}
