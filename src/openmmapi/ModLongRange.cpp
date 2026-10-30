#include "ModLongRange.h"
#include "ModLongRangeImpl.h"

auto Modify::ModLongRange::createImpl() const -> OpenMM::ForceImpl * {
    return new ModLongRangeImpl(*this);
}
