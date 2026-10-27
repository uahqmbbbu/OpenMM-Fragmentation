#include "ReferenceModifyKernel.h"

auto Modify::ReferenceModifyKernel::initialize(
    const OpenMM::System &system, const ModifyForce &force) -> void {}

auto Modify::ReferenceModifyKernel::execute(OpenMM::ContextImpl &context,
                                            bool includeForces,
                                            bool includeEnergy,
                                            int groups) -> double {
    return 0.0;
}
