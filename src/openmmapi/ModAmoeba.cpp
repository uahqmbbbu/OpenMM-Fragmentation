#include "ModAmoeba.h"
#include "ModAmoebaImpl.h"

auto Modify::ModAmoeba::createImpl() const -> OpenMM::ForceImpl * {
    return new ModAmoebaImpl(*this);
}
