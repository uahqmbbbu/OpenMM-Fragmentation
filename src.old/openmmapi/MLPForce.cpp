#include "MLPForce.h"
#include "MLPImpl.h"

auto MLP::MLPForce::createImpl() const -> OpenMM::ForceImpl * {
    return new MLPImpl(*this);
}
