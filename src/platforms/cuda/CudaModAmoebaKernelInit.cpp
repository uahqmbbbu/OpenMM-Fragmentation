#include "CudaModAmoebaKernel.h"
#include "platforms/common/ModAmoebaSetup.h"

#include <algorithm>
#include <limits>

#include <openmm/OpenMMException.h>

namespace {

auto UploadParameters(OpenMM::CudaContext &cu,
                      const Modify::amoeba::Setup &setup,
                      OpenMM::CudaArray &site_axes,
                      OpenMM::CudaArray &local_multipoles,
                      OpenMM::CudaArray &site_damping,
                      OpenMM::CudaArray &site_polarity,
                      OpenMM::CudaArray &vdw_parent,
                      OpenMM::CudaArray &vdw_reduction) -> void {
    const int N = setup.N;
    const int real_size =
        cu.getUseDoublePrecision() ? sizeof(double) : sizeof(float);

    std::vector<int4> axes(N);
    std::vector<double> multipoles(13 * static_cast<std::size_t>(N));
    std::vector<double> damping(2 * static_cast<std::size_t>(N));
    std::vector<double> polarity(N);
    std::vector<int> parent(N);
    std::vector<double> reduction(N);
    for (std::size_t i = 0; i < setup.multipole_sites.size(); ++i) {
        const auto &site = setup.multipole_sites[i];
        axes[i] = int4{.x = site.axis_type,
                       .y = site.atom_z,
                       .z = site.atom_x,
                       .w = site.atom_y};
        auto *m = &multipoles[13 * i];
        m[0] = site.local.charge;
        std::ranges::copy(site.local.dipole, m + 1);
        std::ranges::copy(site.local.quadrupole, m + 4);
        damping[2 * i] = site.thole;
        damping[2 * i + 1] = site.damping_factor;
        polarity[i] = site.polarity;
        parent[i] = setup.vdw_sites[i].parent;
        reduction[i] = setup.vdw_sites[i].reduction;
    }

    site_axes.initialize<int4>(cu, N, "modAmoebaSiteAxes");
    local_multipoles.initialize(cu, multipoles.size(), real_size,
                                "modAmoebaLocalMultipoles");
    site_damping.initialize(cu, damping.size(), real_size,
                            "modAmoebaSiteDamping");
    site_polarity.initialize(cu, N, real_size, "modAmoebaSitePolarity");
    vdw_parent.initialize<int>(cu, N, "modAmoebaVdwParent");
    vdw_reduction.initialize(cu, N, real_size, "modAmoebaVdwReduction");

    site_axes.upload(axes);
    local_multipoles.upload(multipoles, true);
    site_damping.upload(damping, true);
    site_polarity.upload(polarity, true);
    vdw_parent.upload(parent);
    vdw_reduction.upload(reduction, true);
}

auto UploadPairs(OpenMM::CudaContext &cu, const Modify::amoeba::Setup &setup,
                 OpenMM::CudaArray &pair_indices, OpenMM::CudaArray &pair_params)
    -> void {
    const std::size_t num_pairs = setup.pairs.size();
    const std::size_t allocation = std::max<std::size_t>(num_pairs, 1);
    const int real_size =
        cu.getUseDoublePrecision() ? sizeof(double) : sizeof(float);

    std::vector<int> indices(2 * allocation, 0);
    std::vector<double> params(3 * allocation, 0.0);
    for (std::size_t k = 0; k < num_pairs; ++k) {
        const auto &pair = setup.pairs[k];
        indices[2 * k] = pair.i;
        indices[2 * k + 1] = pair.j;
        params[3 * k] = pair.sigma;
        params[3 * k + 1] = pair.epsilon;
        params[3 * k + 2] = pair.mscale;
    }
    pair_indices.initialize<int>(cu, indices.size(), "modAmoebaPairIndices");
    pair_params.initialize(cu, params.size(), real_size, "modAmoebaPairParams");
    pair_indices.upload(indices);
    pair_params.upload(params, true);
}

// 溶质全部 N(N-1)/2 个原子对（i < j），供 mutual SCF 的偶极场与诱导–诱导力
// 使用；N 为几百时只占数 MB。调用方保证 S 非空，因而 N >= 2
auto UploadSolutePairs(OpenMM::CudaContext &cu, int N,
                       OpenMM::CudaArray &solute_pair_indices) -> int {
    const std::size_t n = N;
    const std::size_t num_pairs = n * (n - 1) / 2;
    if (num_pairs > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: too many solute atoms for the all-pair list");
    }
    std::vector<int2> indices;
    indices.reserve(num_pairs);
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            indices.push_back(int2{.x = i, .y = j});
        }
    }
    solute_pair_indices.initialize<int2>(cu, indices.size(),
                                         "modAmoebaSolutePairIndices");
    solute_pair_indices.upload(indices);
    return static_cast<int>(num_pairs);
}

} // namespace

auto Modify::CudaModAmoebaKernel::initialize(const OpenMM::System &system,
                                             const ModAmoeba &force) -> void {
    cu->setAsCurrent();
    const auto setup = amoeba::LoadSetup(system, force);

    N = setup.N;
    num_pairs = static_cast<int>(setup.pairs.size());
    polarization = setup.polarization;
    solute_context = setup.solute_context;

    atom_map.initialize(*cu, setup.solute_to_full);
    solute.initialize(*cu, N);
    UploadParameters(*cu, setup, site_axes, local_multipoles, site_damping,
                     site_polarity, vdw_parent, vdw_reduction);
    UploadPairs(*cu, setup, pair_indices, pair_params);

    const int real_size =
        cu->getUseDoublePrecision() ? sizeof(double) : sizeof(float);
    const int real4_size = 4 * real_size;
    const auto n = static_cast<std::size_t>(std::max(N, 1));
    positions.initialize(*cu, n, real4_size, "modAmoebaPositions");
    vdw_positions.initialize(*cu, n, real4_size, "modAmoebaVdwPositions");
    lab_multipoles.initialize(*cu, 13 * n, real_size, "modAmoebaLabMultipoles");
    induced_dipoles.initialize(*cu, 3 * n, real_size, "modAmoebaInduced");
    torques.initialize<unsigned long long>(*cu, 3 * n, "modAmoebaTorques");
    fields.initialize<unsigned long long>(*cu, 3 * n, "modAmoebaFields");
    // 永久场的计算不读诱导偶极，但仍会经过同一函数；mutual SCF 以上一步的
    // nu 为初值，第一步从零开始
    induced_dipoles.upload(std::vector<double>(3 * n, 0.0), true);
    if (polarization.mutual) {
        scf_residual.initialize(*cu, 3 * n, real_size, "modAmoebaScfResidual");
        scf_direction.initialize(*cu, 3 * n, real_size,
                                 "modAmoebaScfDirection");
        scf_state.initialize<double>(*cu, 5, "modAmoebaScfState");
        if (num_pairs > 0) {
            num_solute_pairs = UploadSolutePairs(*cu, N, solute_pair_indices);
        }
    }

    compileKernels(setup.vdw_potential);
}
