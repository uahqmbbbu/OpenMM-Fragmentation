#include "ModMM.h"
#include "ModMMImpl.h"

auto Modify::ModMM::createImpl() const -> OpenMM::ForceImpl * {
    return new ModMMImpl(*this);
}
