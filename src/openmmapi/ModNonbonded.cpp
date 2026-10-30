#include "ModNonbonded.h"
#include "ModNonbondedImpl.h"

auto Modify::ModNonbonded::createImpl() const -> OpenMM::ForceImpl * {
    return new ModNonbondedImpl(*this);
}
