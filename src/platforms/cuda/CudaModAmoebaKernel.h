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
class AmoebaMultipoleForce;
class Context;
} // namespace OpenMM

namespace Modify {

// ReferenceModAmoebaKernel 的 CUDA 实现：溶质 Context 给出 -E_sol、-F_sol
// 与 SCF 诱导偶极 mu_sol；溶质片段间非键对上的 permanent multipole + mu_sol
// 静电以及 vdW 在本卡上计算。溶质 Context 可在 Reference 或另一张卡上。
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
    // getInducedDipoles() 不是 const 成员，只能保存非 const 指针
    OpenMM::AmoebaMultipoleForce *solute_multipole{nullptr};

    int N{0};
    int num_pairs{0};
    CudaAtomMapping atom_map;
    CudaSoluteContext solute;

    // 初始化后不变的参数（溶质编号）
    OpenMM::CudaArray site_axes;        // int4: axis_type, z, x, y
    OpenMM::CudaArray local_multipoles; // real[13N]
    OpenMM::CudaArray site_damping;     // real[2N]: thole, damping
    OpenMM::CudaArray vdw_parent;       // int[N]
    OpenMM::CudaArray vdw_reduction;    // real[N]
    OpenMM::CudaArray pair_indices;     // int[2P]
    OpenMM::CudaArray pair_vdw;         // real[2P]: sigma, epsilon

    // 每步更新的工作区
    std::vector<OpenMM::Vec3> solute_induced_dipoles;
    std::vector<double> induced_host;
    OpenMM::CudaArray positions;       // real4[N]
    OpenMM::CudaArray vdw_positions;   // real4[N]
    OpenMM::CudaArray lab_multipoles;  // real[13N]
    OpenMM::CudaArray induced_dipoles; // real[3N]
    OpenMM::CudaArray torques;         // fixed point[3N]

    CUmodule module{nullptr};
    CUfunction gather_kernel{nullptr};
    CUfunction update_sites_kernel{nullptr};
    CUfunction pair_kernel{nullptr};
    CUfunction map_torque_kernel{nullptr};
    auto compileKernels(amoeba::VdwPotential vdw_potential) -> void;
    auto computePairs(bool includeForces, bool includeEnergy) -> void;
};

} // namespace Modify
