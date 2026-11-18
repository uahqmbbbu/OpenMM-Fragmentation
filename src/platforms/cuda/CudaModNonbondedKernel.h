#pragma once

#include <string>
#include <utility>
#include <vector>

#include "CudaAtomMapping.h"
#include "CudaModifyCommon.h"
#include "ModNonbondedKernel.h"
#include "platforms/common/ModNonbondedSetup.h"

namespace Modify {
class CudaModNonbondedKernel : public ModNonbondedKernel {
  public:
    CudaModNonbondedKernel(std::string name, const OpenMM::Platform &platform,
                           OpenMM::ContextImpl &context)
        : ModNonbondedKernel(std::move(name), platform),
          cu(&GetCudaContext(context)) {}

    auto initialize(const OpenMM::System &system, const ModNonbonded &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    OpenMM::CudaContext *cu{nullptr};

    CudaAtomMapping atom_map;

    int num_pairs{0};
    OpenMM::CudaArray pairs;
    OpenMM::CudaArray qq;
    OpenMM::CudaArray lj1;
    OpenMM::CudaArray lj2;
    OpenMM::CudaArray lj3;
    OpenMM::CudaArray lj4;
    auto uploadPairs(const amber::Setup &setup) -> void;

    CUmodule module{nullptr};
    CUfunction pair_kernel{nullptr};
};

} // namespace Modify
