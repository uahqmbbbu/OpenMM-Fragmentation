#include "ModifyForce.h"
#include "ModifyImpl.h"

auto Modify::ModifyForce::createImpl() const -> OpenMM::ForceImpl * {
    return new ModifyImpl(*this);
}
