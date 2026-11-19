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
#include <openmm/State.h>
#include <openmm/internal/ContextImpl.h>

namespace {

constexpr int thread_block_size = 128;

auto ToString(double value) -> std::string {
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

auto GetAmoebaDefines(Modify::amoeba::VdwPotential vdw_potential)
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
    if (vdw_potential == Modify::amoeba::VdwPotential::LennardJones) {
        defines["AMOEBA_VDW_LENNARD_JONES"] = "1";
    }
    return defines;
}

} // namespace

auto Modify::CudaModAmoebaKernel::compileKernels(
    amoeba::VdwPotential vdw_potential) -> void {
    module =
        cu->createModule(GetCudaModifyCommonSource() + GetCudaModAmoebaSource(),
                         GetAmoebaDefines(vdw_potential));
    gather_kernel = cu->getKernel(module, "modAmoebaGatherPositions");
    update_sites_kernel = cu->getKernel(module, "modAmoebaUpdateSites");
    field_kernel = cu->getKernel(module, "modAmoebaPermanentField");
    induce_kernel = cu->getKernel(module, "modAmoebaInduceDirect");
    pair_kernel = cu->getKernel(module, "modAmoebaPairs");
    map_torque_kernel = cu->getKernel(module, "modAmoebaMapTorque");
}

auto Modify::CudaModAmoebaKernel::execute(OpenMM::ContextImpl &context,
                                          bool includeForces,
                                          bool includeEnergy, int) -> double {
    cu->setAsCurrent();
    if (!includeForces && !includeEnergy) { return 0.0; }

    // 溶质扣除：-E_sol、-F_sol，溶质 Context 自己做 SCF
    solute.setPositions(context, atom_map, *solute_context);
    const OpenMM::State solute_state =
        solute_context->getState(OpenMM::State::Energy | OpenMM::State::Forces);
    const double solute_energy = solute_state.getPotentialEnergy();

    // 溶质 Context 可能切换了当前 CUDA Context
    cu->setAsCurrent();
    if (includeForces) {
        solute.addForces(atom_map, solute_state.getForces(), -1.0);
    }
    if (num_pairs > 0) { computePairs(includeForces, includeEnergy); }
    // E_LR 已累加到能量缓冲
    return includeEnergy ? -solute_energy : 0.0;
}

// 片段间修正：E_LR、F_LR，诱导偶极 nu 由片段间永久场求出
auto Modify::CudaModAmoebaKernel::computePairs(bool includeForces,
                                               bool includeEnergy) -> void {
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
                           &fields.getDevicePointer(),
                           &num_atoms};
    cu->executeKernel(update_sites_kernel, update_args, N, thread_block_size);

    const int energy_work_units =
        static_cast<int>(cu->getEnergyBuffer().getSize()) / thread_block_size *
        thread_block_size;
    const int pair_work_units = std::min(num_pairs, energy_work_units);
    void *field_args[] = {&fields.getDevicePointer(),
                          &positions.getDevicePointer(),
                          &lab_multipoles.getDevicePointer(),
                          &induced_dipoles.getDevicePointer(),
                          &site_damping.getDevicePointer(),
                          &pair_indices.getDevicePointer(),
                          &num_pairs,
                          &num_atoms};
    cu->executeKernel(field_kernel, field_args, pair_work_units,
                      thread_block_size);
    void *induce_args[] = {&fields.getDevicePointer(),
                           &site_polarity.getDevicePointer(),
                           &induced_dipoles.getDevicePointer(), &num_atoms};
    cu->executeKernel(induce_kernel, induce_args, N, thread_block_size);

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
}
