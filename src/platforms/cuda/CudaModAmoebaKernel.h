#pragma once

#include <string>
#include <utility>
#include <vector>

#include "CudaAtomMapping.h"
#include "CudaModifyCommon.h"
#include "ModAmoebaKernel.h"
#include "platforms/common/ModAmoebaSetup.h"

#include <openmm/Vec3.h>

namespace OpenMM {
class AmoebaMultipoleForce;
} // namespace OpenMM

namespace Modify {

// ReferenceModAmoebaKernel 的 CUDA 实现：溶质片段间非键对上的
// permanent multipole + 全体系诱导偶极静电，以及 buffered 14-7 vdW。
// 诱导偶极经 getInducedDipoles() 从同一 Context 的 AMOEBA SCF 结果下载，
// 因此 ModAmoeba 必须排在 AmoebaMultipoleForce 之后执行。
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
    OpenMM::AmoebaMultipoleForce *full_multipole{nullptr};
    bool in_execute{false};

    int N{0};
    int num_pairs{0};
    std::vector<int> solute_to_full;
    CudaAtomMapping atom_map;

    // 初始化后不变的参数（溶质编号）
    OpenMM::CudaArray site_axes;        // int4: axis_type, z, x, y
    OpenMM::CudaArray local_multipoles; // real[13N]
    OpenMM::CudaArray site_damping;     // real[2N]: thole, damping
    OpenMM::CudaArray vdw_parent;       // int[N]
    OpenMM::CudaArray vdw_reduction;    // real[N]
    OpenMM::CudaArray pair_indices;     // int[2P]
    OpenMM::CudaArray pair_vdw;         // real[2P]: sigma, epsilon

    // 每步更新的工作区
    std::vector<OpenMM::Vec3> full_induced_dipoles;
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
    auto compileKernels(const amoeba::VdwSettings &vdw) -> void;
};

} // namespace Modify
