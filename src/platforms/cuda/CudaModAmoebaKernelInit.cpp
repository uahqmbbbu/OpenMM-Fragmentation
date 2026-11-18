#include "CudaModAmoebaKernel.h"
#include "platforms/common/ModAmoebaSetup.h"

#include <algorithm>

#include <openmm/OpenMMException.h>

namespace {

auto UploadParameters(OpenMM::CudaContext &cu,
                      const Modify::amoeba::Setup &setup,
                      OpenMM::CudaArray &site_axes,
                      OpenMM::CudaArray &local_multipoles,
                      OpenMM::CudaArray &site_damping,
                      OpenMM::CudaArray &vdw_parent,
                      OpenMM::CudaArray &vdw_reduction) -> void {
    const int N = setup.N;
    const int real_size =
        cu.getUseDoublePrecision() ? sizeof(double) : sizeof(float);

    std::vector<int4> axes(N);
    std::vector<double> multipoles(13 * static_cast<std::size_t>(N));
    std::vector<double> damping(2 * static_cast<std::size_t>(N));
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
        parent[i] = setup.vdw_sites[i].parent;
        reduction[i] = setup.vdw_sites[i].reduction;
    }

    site_axes.initialize<int4>(cu, N, "modAmoebaSiteAxes");
    local_multipoles.initialize(cu, multipoles.size(), real_size,
                                "modAmoebaLocalMultipoles");
    site_damping.initialize(cu, damping.size(), real_size,
                            "modAmoebaSiteDamping");
    vdw_parent.initialize<int>(cu, N, "modAmoebaVdwParent");
    vdw_reduction.initialize(cu, N, real_size, "modAmoebaVdwReduction");

    site_axes.upload(axes);
    local_multipoles.upload(multipoles, true);
    site_damping.upload(damping, true);
    vdw_parent.upload(parent);
    vdw_reduction.upload(reduction, true);
}

auto UploadPairs(OpenMM::CudaContext &cu, const Modify::amoeba::Setup &setup,
                 OpenMM::CudaArray &pair_indices, OpenMM::CudaArray &pair_vdw)
    -> void {
    const std::size_t num_pairs = setup.pairs.size();
    const std::size_t allocation = std::max<std::size_t>(num_pairs, 1);
    const int real_size =
        cu.getUseDoublePrecision() ? sizeof(double) : sizeof(float);

    std::vector<int> indices(2 * allocation, 0);
    std::vector<double> vdw(2 * allocation, 0.0);
    for (std::size_t k = 0; k < num_pairs; ++k) {
        const auto &pair = setup.pairs[k];
        indices[2 * k] = pair.i;
        indices[2 * k + 1] = pair.j;
        vdw[2 * k] = pair.sigma;
        vdw[2 * k + 1] = pair.epsilon;
    }
    pair_indices.initialize<int>(cu, indices.size(), "modAmoebaPairIndices");
    pair_vdw.initialize(cu, vdw.size(), real_size, "modAmoebaPairVdw");
    pair_indices.upload(indices);
    pair_vdw.upload(vdw, true);
}

} // namespace

auto Modify::CudaModAmoebaKernel::initialize(const OpenMM::System &system,
                                             const ModAmoeba &force) -> void {
    cu->setAsCurrent();
    mod_amoeba = &force;
    const auto setup = amoeba::LoadSetup(system, force);

    // 诱导偶极经 getInducedDipoles() 读取：若本步 AmoebaMultipoleForce
    // 尚未执行，CUDA 平台会在本 Kernel 内递归调用 calcForcesAndEnergy
    int own_index = -1;
    for (int i = 0; i < system.getNumForces(); ++i) {
        if (&system.getForce(i) == &force) { own_index = i; }
    }
    if (own_index >= 0 && own_index < setup.full_multipole_index) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: on CUDA, ModAmoeba must be added to the System after "
            "AmoebaMultipoleForce");
    }

    N = setup.N;
    num_pairs = static_cast<int>(setup.pairs.size());
    solute_to_full = setup.solute_to_full;
    full_multipole = setup.full_multipole;
    vdw_cutoff_sq = setup.vdw_cutoff_sq;

    atom_map.initialize(*cu, solute_to_full);
    UploadParameters(*cu, setup, site_axes, local_multipoles, site_damping,
                     vdw_parent, vdw_reduction);
    UploadPairs(*cu, setup, pair_indices, pair_vdw);

    const int real_size =
        cu->getUseDoublePrecision() ? sizeof(double) : sizeof(float);
    const int real4_size = 4 * real_size;
    const auto n = static_cast<std::size_t>(std::max(N, 1));
    positions.initialize(*cu, n, real4_size, "modAmoebaPositions");
    vdw_positions.initialize(*cu, n, real4_size, "modAmoebaVdwPositions");
    lab_multipoles.initialize(*cu, 13 * n, real_size, "modAmoebaLabMultipoles");
    induced_dipoles.initialize(*cu, 3 * n, real_size, "modAmoebaInduced");
    torques.initialize<unsigned long long>(*cu, 3 * n, "modAmoebaTorques");
    induced_host.assign(3 * n, 0.0);

    compileKernels();
}
