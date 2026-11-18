#include "CudaModAmoebaKernel.h"
#include "CudaModAmoebaSources.h"
#include "platforms/common/ModAmoebaSetup.h"
#include "unit.h"

#include <algorithm>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/Context.h>
#include <openmm/OpenMMException.h>
#include <openmm/internal/ContextImpl.h>

namespace {

constexpr int thread_block_size = 128;

auto ToString(double value) -> std::string {
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

auto GetAmoebaDefines(const Modify::amoeba::VdwSettings &vdw)
    -> std::map<std::string, std::string> {
    using M = OpenMM::AmoebaMultipoleForce;
    std::map<std::string, std::string> defines;
    defines["AMOEBA_Z_THEN_X"] = std::to_string(M::ZThenX);
    defines["AMOEBA_BISECTOR"] = std::to_string(M::Bisector);
    defines["AMOEBA_Z_BISECT"] = std::to_string(M::ZBisect);
    defines["AMOEBA_THREE_FOLD"] = std::to_string(M::ThreeFold);
    defines["AMOEBA_Z_ONLY"] = std::to_string(M::ZOnly);
    defines["AMOEBA_NO_AXIS_TYPE"] = std::to_string(M::NoAxisType);
    defines["AMOEBA_INV_4PI_EPSILON0"] = ToString(unit::INV_4PI_EPSILON0);
    if (vdw.potential == Modify::amoeba::VdwPotential::LennardJones) {
        defines["AMOEBA_VDW_LENNARD_JONES"] = "1";
    }
    if (vdw.kind == Modify::amoeba::VdwKind::Taper) {
        defines["AMOEBA_VDW_TAPER"] = "1";
        defines["AMOEBA_VDW_CUTOFF_SQ"] = ToString(vdw.cutoff_sq);
        defines["AMOEBA_VDW_TAPER_CUTOFF"] = ToString(vdw.taper_cutoff);
        defines["AMOEBA_VDW_C3"] = ToString(vdw.c3);
        defines["AMOEBA_VDW_C4"] = ToString(vdw.c4);
        defines["AMOEBA_VDW_C5"] = ToString(vdw.c5);
    }
    return defines;
}

// execute 期间若被 getInducedDipoles() 递归调用则报错，而不是静默地
// 在被清空的力缓冲上重复累加
class ReentryGuard {
  public:
    explicit ReentryGuard(bool &flag) : flag(flag) {
        if (flag) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: re-entered while reading induced dipoles; "
                "AmoebaMultipoleForce must be evaluated before ModAmoeba "
                "for the current positions");
        }
        flag = true;
    }
    ~ReentryGuard() { flag = false; }
    ReentryGuard(const ReentryGuard &) = delete;
    auto operator=(const ReentryGuard &) -> ReentryGuard & = delete;

  private:
    bool &flag;
};

} // namespace

auto Modify::CudaModAmoebaKernel::compileKernels(const amoeba::VdwSettings &vdw)
    -> void {
    module =
        cu->createModule(GetCudaModifyCommonSource() + GetCudaModAmoebaSource(),
                         GetAmoebaDefines(vdw));
    gather_kernel = cu->getKernel(module, "modAmoebaGatherPositions");
    update_sites_kernel = cu->getKernel(module, "modAmoebaUpdateSites");
    pair_kernel = cu->getKernel(module, "modAmoebaPairs");
    map_torque_kernel = cu->getKernel(module, "modAmoebaMapTorque");
}

auto Modify::CudaModAmoebaKernel::execute(OpenMM::ContextImpl &context,
                                          bool includeForces,
                                          bool includeEnergy, int) -> double {
    // 递归调用来自 getInducedDipoles() 内的 calcForcesAndEnergy(false, false)，
    // 须在下面的提前返回之前检查
    const ReentryGuard guard(in_execute);
    if (N == 0 || num_pairs == 0 || (!includeForces && !includeEnergy)) {
        return 0.0;
    }
    // ModAmoeba 挂在 full System 上，所在 Context 即 full Context
    full_multipole->getInducedDipoles(context.getOwner(), full_induced_dipoles);
    for (std::size_t i = 0; i < solute_to_full.size(); ++i) {
        const auto &dipole = full_induced_dipoles[solute_to_full[i]];
        induced_host[3 * i] = dipole[0];
        induced_host[3 * i + 1] = dipole[1];
        induced_host[3 * i + 2] = dipole[2];
    }
    induced_dipoles.upload(induced_host, true);

    auto &cell_offsets = atom_map.updateCellOffsets();
    auto box = GetCudaBoxVectors(*cu);

    int num_atoms = N;
    int padded_num_atoms = cu->getPaddedNumAtoms();
    int include_forces = includeForces ? 1 : 0;
    int include_energy = includeEnergy ? 1 : 0;

    void *gather_args[] = {&cu->getPosq().getDevicePointer(),
                           &atom_map.getDeviceArray().getDevicePointer(),
                           &cell_offsets.getDevicePointer(),
                           &positions.getDevicePointer(),
                           &num_atoms,
                           &box.a,
                           &box.b,
                           &box.c};
    cu->executeKernel(gather_kernel, gather_args, N, thread_block_size);

    void *update_args[] = {&positions.getDevicePointer(),
                           &site_axes.getDevicePointer(),
                           &local_multipoles.getDevicePointer(),
                           &vdw_parent.getDevicePointer(),
                           &vdw_reduction.getDevicePointer(),
                           &lab_multipoles.getDevicePointer(),
                           &vdw_positions.getDevicePointer(),
                           &torques.getDevicePointer(),
                           &num_atoms};
    cu->executeKernel(update_sites_kernel, update_args, N, thread_block_size);

    void *pair_args[] = {&cu->getForce().getDevicePointer(),
                         &torques.getDevicePointer(),
                         &cu->getEnergyBuffer().getDevicePointer(),
                         &positions.getDevicePointer(),
                         &vdw_positions.getDevicePointer(),
                         &lab_multipoles.getDevicePointer(),
                         &induced_dipoles.getDevicePointer(),
                         &site_damping.getDevicePointer(),
                         &vdw_parent.getDevicePointer(),
                         &vdw_reduction.getDevicePointer(),
                         &atom_map.getDeviceArray().getDevicePointer(),
                         &pair_indices.getDevicePointer(),
                         &pair_vdw.getDevicePointer(),
                         &num_pairs,
                         &num_atoms,
                         &padded_num_atoms,
                         &include_forces,
                         &include_energy};
    const int energy_work_units =
        static_cast<int>(cu->getEnergyBuffer().getSize()) / thread_block_size *
        thread_block_size;
    const int pair_work_units = std::min(num_pairs, energy_work_units);
    cu->executeKernel(pair_kernel, pair_args, pair_work_units,
                      thread_block_size);

    if (includeForces) {
        void *torque_args[] = {&positions.getDevicePointer(),
                               &site_axes.getDevicePointer(),
                               &torques.getDevicePointer(),
                               &atom_map.getDeviceArray().getDevicePointer(),
                               &cu->getForce().getDevicePointer(),
                               &num_atoms,
                               &padded_num_atoms};
        cu->executeKernel(map_torque_kernel, torque_args, N, thread_block_size);
    }
    return 0.0;
}
