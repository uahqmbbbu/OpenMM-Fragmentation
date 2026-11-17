#include "ReferenceModAmoebaKernel.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/OpenMMException.h>
#include <openmm/internal/AmoebaVdwForceImpl.h>

#include <algorithm>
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
} // namespace

auto Modify::ReferenceModAmoebaKernel::extractParameters(
    const OpenMM::System &solute_system) -> void {
    const auto *multipole =
        amoeba::FindForce<OpenMM::AmoebaMultipoleForce>(solute_system);
    const auto *vdw = amoeba::FindForce<OpenMM::AmoebaVdwForce>(solute_system);
    if (multipole == nullptr || vdw == nullptr) {
        throw OpenMM::OpenMMException("ModAmoeba: Multipole and Vdw forces are "
                                      "required in solute System");
    }
    if (multipole->getNumMultipoles() != N || vdw->getNumParticles() != N) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: AMOEBA particle counts do not match solute System");
    }
    if (vdw->getPotentialFunction() != OpenMM::AmoebaVdwForce::Buffered147) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: only buffered 14-7 vdW is supported");
    }
    if (vdw->getAlchemicalMethod() != OpenMM::AmoebaVdwForce::None) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: alchemical vdW is not supported");
    }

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

    const auto &nb_i = mod_amoeba->getNonbondedI();
    const auto &nb_j = mod_amoeba->getNonbondedJ();
    if (nb_i.size() != nb_j.size()) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: nonbonded pair lists differ in length");
    }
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
