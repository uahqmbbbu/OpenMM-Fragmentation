#include "ModMLP.h"
#include "ModMLPImpl.h"

auto Modify::ModMLP::createImpl() const -> OpenMM::ForceImpl * {
    return new ModMLPImpl(*this);
}
