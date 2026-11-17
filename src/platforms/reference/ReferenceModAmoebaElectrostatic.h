#pragma once

#include "ReferenceModAmoebaTypes.h"

namespace Modify::amoeba {

// 单对 permanent multipole + 诱导偶极静电作用（非周期、无截断）
auto ComputeMultipolePair(const LabMultipole &i, const LabMultipole &j)
    -> MultipolePairResult;

} // namespace Modify::amoeba
