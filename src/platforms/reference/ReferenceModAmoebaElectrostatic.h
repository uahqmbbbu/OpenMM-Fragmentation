#pragma once

#include "ReferenceModAmoebaTypes.h"

namespace Modify::amoeba {

// 单对 permanent multipole + 诱导偶极静电作用（非周期、无截断），同时给出
// 双方永久多极在对方处的场。mutual 为 false 时不含诱导偶极之间的作用
auto ComputeMultipolePair(const LabMultipole &i, const LabMultipole &j,
                          bool mutual) -> MultipolePairResult;

} // namespace Modify::amoeba
