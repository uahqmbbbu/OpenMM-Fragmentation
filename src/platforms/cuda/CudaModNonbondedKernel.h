#pragma once

#include <cstdint>
#include <string>
#include <utility>

#include "CudaAtomMapping.h"
#include "CudaModifyCommon.h"
#include "ModNonbondedKernel.h"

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

    double cutsq{0.0};
    std::uint8_t amber_method{0};

    int N{0};
    int num_pairs{0};
    OpenMM::CudaArray pairs;
    OpenMM::CudaArray qq;
    OpenMM::CudaArray lj1;
    OpenMM::CudaArray lj2;
    OpenMM::CudaArray lj3;
    OpenMM::CudaArray lj4;

    CUmodule module{nullptr};
    CUfunction pair_kernel{nullptr};
};

} // namespace Modify
