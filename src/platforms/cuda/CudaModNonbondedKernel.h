#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "CudaAtomMapping.h"
#include "CudaModifyCommon.h"
#include "ModNonbondedKernel.h"

namespace OpenMM {
class NonbondedForce;
}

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
    CudaAtomMapping atom_map;
    const OpenMM::System *solute_system{nullptr};
    OpenMM::CudaContext *cu{nullptr};
    double cutsq{0.0};

    int N{0};
    const OpenMM::NonbondedForce *nonbonded{nullptr};
    std::uint8_t amber_method{0};
    std::vector<int> nb_i;
    std::vector<int> nb_j;

    std::vector<double> nb_charge;
    std::vector<double> nb_sigma;
    std::vector<double> nb_epsilon;
    auto extractNonbondedParameters(const OpenMM::System &system) -> void;

    int num_pairs{0};
    OpenMM::CudaArray pairs;
    OpenMM::CudaArray qq;
    OpenMM::CudaArray lj1;
    OpenMM::CudaArray lj2;
    OpenMM::CudaArray lj3;
    OpenMM::CudaArray lj4;
    auto buildAmberMatrix() -> void;

    CUmodule module{nullptr};
    CUfunction pair_kernel{nullptr};
};

} // namespace Modify
