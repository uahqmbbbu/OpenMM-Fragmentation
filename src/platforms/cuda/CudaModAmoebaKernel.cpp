#include "CudaModAmoebaKernel.h"
#include "CudaModAmoebaSources.h"
#include "platforms/common/ModAmoebaSetup.h"
#include "unit.h"

#include <algorithm>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/Context.h>
#include <openmm/OpenMMException.h>
#include <openmm/State.h>
#include <openmm/internal/ContextImpl.h>

namespace {

constexpr int thread_block_size = 128;
// mutual SCF 的单 block kernel 线程数（2 的幂）
constexpr int scf_block_size = 512;
// mutual SCF 每排入这么多步迭代才下载一次设备端状态；收敛后的多余迭代在设备端
// 直接返回，不改变结果，只是省掉每步一次的主机同步
constexpr int scf_check_interval = 8;
// 与 kernel 源码中的 AMOEBA_SCF_* 下标一致
constexpr int scf_status = 2;
constexpr int scf_iterations = 3;
constexpr int scf_residual_energy = 4;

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
    defines["AMOEBA_DEBYE_PER_E_NM"] = ToString(Modify::amoeba::DEBYE_PER_E_NM);
    defines["AMOEBA_SCF_BLOCK_SIZE"] = std::to_string(scf_block_size);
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
    dipole_field_kernel = cu->getKernel(module, "modAmoebaDipoleField");
    scf_init_kernel = cu->getKernel(module, "modAmoebaScfInit");
    scf_step_kernel = cu->getKernel(module, "modAmoebaScfStep");
    pair_kernel = cu->getKernel(module, "modAmoebaPairs");
    induced_pair_kernel = cu->getKernel(module, "modAmoebaInducedPairs");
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
    double residual_energy = 0.0;
    if (num_pairs > 0) {
        residual_energy = computePairs(includeForces, includeEnergy);
    }
    // E_LR 的成对部分已累加到能量缓冲
    return includeEnergy ? residual_energy - solute_energy : 0.0;
}

// 片段间修正：E_LR、F_LR。永久场、多极静电与 vdW 在 S 上，Mutual 时偶极
// 耦合（SCF 的偶极场与诱导–诱导力）在溶质全部原子对上
auto Modify::CudaModAmoebaKernel::computePairs(bool includeForces,
                                               bool includeEnergy) -> double {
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
    double residual_energy = 0.0;
    if (polarization.mutual) {
        residual_energy = solveMutualDipoles();
    } else {
        void *induce_args[] = {&fields.getDevicePointer(),
                               &site_polarity.getDevicePointer(),
                               &induced_dipoles.getDevicePointer(), &num_atoms};
        cu->executeKernel(induce_kernel, induce_args, N, thread_block_size);
    }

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
                         &pair_params.getDevicePointer(),
                         &num_pairs,
                         &num_atoms,
                         &padded_num_atoms,
                         &include_forces,
                         &include_energy};
    cu->executeKernel(pair_kernel, pair_args, pair_work_units,
                      thread_block_size);
    // 诱导–诱导力遍历溶质全部原子对，S 上不另算；能量已含在残差项与成对
    // 公式中
    if (includeForces && polarization.mutual) {
        void *induced_args[] = {&cu->getForce().getDevicePointer(),
                                &positions.getDevicePointer(),
                                &induced_dipoles.getDevicePointer(),
                                &site_damping.getDevicePointer(),
                                &atom_map.getDeviceArray().getDevicePointer(),
                                &solute_pair_indices.getDevicePointer(),
                                &num_solute_pairs,
                                &padded_num_atoms};
        cu->executeKernel(induced_pair_kernel, induced_args, num_solute_pairs,
                          thread_block_size);
    }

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
    return residual_energy;
}

// fields 中已是 S 上的永久场 G。先累加 T nu（nu 为上一步的诱导偶极，T 遍历
// 溶质全部原子对）得到初始残差，再按 scf_check_interval 成批排入共轭梯度迭代，
// 每批只下载一次设备端状态。返回 -nu·r / 2，见
// ReferenceModAmoebaKernel::solveMutualDipoles
auto Modify::CudaModAmoebaKernel::solveMutualDipoles() -> double {
    int num_atoms = N;
    double target_epsilon = polarization.target_epsilon;
    int max_iterations = polarization.max_iterations;
    CUdeviceptr no_state = 0;

    const auto dipole_field = [&](OpenMM::CudaArray &dipoles,
                                  CUdeviceptr &state) {
        void *args[] = {&fields.getDevicePointer(),
                        &positions.getDevicePointer(),
                        &dipoles.getDevicePointer(),
                        &site_damping.getDevicePointer(),
                        &solute_pair_indices.getDevicePointer(),
                        &state,
                        &num_solute_pairs,
                        &num_atoms};
        cu->executeKernel(dipole_field_kernel, args, num_solute_pairs,
                          thread_block_size);
    };
    void *scf_args[] = {&fields.getDevicePointer(),
                        &site_polarity.getDevicePointer(),
                        &induced_dipoles.getDevicePointer(),
                        &scf_residual.getDevicePointer(),
                        &scf_direction.getDevicePointer(),
                        &scf_state.getDevicePointer(),
                        &num_atoms,
                        &target_epsilon,
                        &max_iterations};

    dipole_field(induced_dipoles, no_state);
    cu->executeKernel(scf_init_kernel, scf_args, scf_block_size,
                      scf_block_size);
    std::vector<double> state;
    for (int queued = 0;;) {
        const int batch = std::min(scf_check_interval, max_iterations - queued);
        for (int k = 0; k < batch; ++k) {
            dipole_field(scf_direction, scf_state.getDevicePointer());
            cu->executeKernel(scf_step_kernel, scf_args, scf_block_size,
                              scf_block_size);
        }
        queued += batch;
        scf_state.download(state);
        const double status = state[scf_status];
        if (status == 1.0) { return state[scf_residual_energy]; }
        if (status == 0.0 && queued < max_iterations) { continue; }
        // 失败时清零 nu，之后的求值不以发散的偶极为初值
        cu->clearBuffer(induced_dipoles);
        if (status == -1.0) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: inter-fragment polarization is not positive "
                "definite");
        }
        if (status == -3.0) {
            throw OpenMM::OpenMMException(
                "ModAmoeba: inter-fragment polarization produced a "
                "non-finite value (NaN or Inf in positions or dipoles)");
        }
        throw OpenMM::OpenMMException(
            "ModAmoeba: inter-fragment induced dipoles did not converge "
            "after " +
            std::to_string(static_cast<int>(state[scf_iterations])) +
            " iterations");
    }
}
