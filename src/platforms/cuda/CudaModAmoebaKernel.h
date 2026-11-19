#pragma once

#include <string>
#include <utility>
#include <vector>

#include "CudaAtomMapping.h"
#include "CudaModifyCommon.h"
#include "CudaSoluteContext.h"
#include "ModAmoebaKernel.h"
#include "platforms/common/ModAmoebaSetup.h"

#include <openmm/Vec3.h>

namespace OpenMM {
class Context;
} // namespace OpenMM

namespace Modify {

// ReferenceModAmoebaKernel 的 CUDA 实现：溶质 Context 给出 -E_sol、-F_sol；
// 片段间永久场 G、诱导偶极 nu（Direct：alpha G / kc；Mutual：设备端预条件
// 共轭梯度解 nu = alpha (G + T_S nu) / kc），以及溶质片段间非键对上的
// permanent multipole + nu 静电与 vdW 在本卡上计算。溶质 Context 可在
// Reference 或另一张卡上。
class CudaModAmoebaKernel : public ModAmoebaKernel {
  public:
    CudaModAmoebaKernel(std::string name, const OpenMM::Platform &platform,
                        OpenMM::ContextImpl &context)
        : ModAmoebaKernel(std::move(name), platform),
          cu(&GetCudaContext(context)) {}

    auto initialize(const OpenMM::System &system, const ModAmoeba &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    OpenMM::CudaContext *cu{nullptr};
    OpenMM::Context *solute_context{nullptr};

    int N{0};
    int num_pairs{0};
    amoeba::Polarization polarization;
    CudaAtomMapping atom_map;
    CudaSoluteContext solute;

    // 初始化后不变的参数（溶质编号）
    OpenMM::CudaArray site_axes;        // int4: axis_type, z, x, y
    OpenMM::CudaArray local_multipoles; // real[13N]
    OpenMM::CudaArray site_damping;     // real[2N]: thole, damping
    OpenMM::CudaArray site_polarity;    // real[N]
    OpenMM::CudaArray vdw_parent;       // int[N]
    OpenMM::CudaArray vdw_reduction;    // real[N]
    OpenMM::CudaArray pair_indices;     // int[2P]
    OpenMM::CudaArray pair_vdw;         // real[2P]: sigma, epsilon

    // 每步更新的工作区
    OpenMM::CudaArray positions;       // real4[N]
    OpenMM::CudaArray vdw_positions;   // real4[N]
    OpenMM::CudaArray lab_multipoles;  // real[13N]
    OpenMM::CudaArray induced_dipoles; // real[3N]
    OpenMM::CudaArray torques;         // fixed point[3N]
    OpenMM::CudaArray fields;          // fixed point[3N]
    // mutual SCF：残差、搜索方向（real[3N]）与设备端标量状态（double[5]）
    OpenMM::CudaArray scf_residual;
    OpenMM::CudaArray scf_direction;
    OpenMM::CudaArray scf_state;

    CUmodule module{nullptr};
    CUfunction gather_kernel{nullptr};
    CUfunction update_sites_kernel{nullptr};
    CUfunction field_kernel{nullptr};
    CUfunction induce_kernel{nullptr};
    CUfunction dipole_field_kernel{nullptr};
    CUfunction scf_init_kernel{nullptr};
    CUfunction scf_step_kernel{nullptr};
    CUfunction pair_kernel{nullptr};
    CUfunction map_torque_kernel{nullptr};
    auto compileKernels(amoeba::VdwPotential vdw_potential, bool mutual)
        -> void;
    // 返回 F_S[nu] 与成对公式能量之差（Direct 时为零）
    auto computePairs(bool includeForces, bool includeEnergy) -> double;
    auto solveMutualDipoles(int pair_work_units) -> double;
};

} // namespace Modify
