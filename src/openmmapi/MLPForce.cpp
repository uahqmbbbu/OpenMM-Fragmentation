#include "MLPForce.h"
#include "MLPImpl.h"

MLP::MLPForce::~MLPForce() {}

auto MLP::MLPForce::createImpl() const -> OpenMM::ForceImpl * {
    return new MLPImpl(*this);
}
