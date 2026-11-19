#pragma once

#include "ReferenceModAmoebaTypes.h"

namespace Modify::amoeba {

// 单对 permanent multipole + 诱导偶极静电作用（非周期、无截断），同时给出
// 双方永久多极在对方处的场。mutual 为 false 时不含诱导偶极之间的作用
auto ComputeMultipolePair(const LabMultipole &i, const LabMultipole &j,
                          bool mutual) -> MultipolePairResult;

// 单对偶极场：dipoleJ 在 i 处、dipoleI 在 j 处的 Thole 阻尼场（含库仑常数），
// 阻尼与 ComputeMultipolePair 的 mutual 力项一致，供 mutual SCF 计算 T_S nu
auto ComputeDipoleFieldPair(const LabMultipole &i, const LabMultipole &j,
                            const OpenMM::Vec3 &dipoleI,
                            const OpenMM::Vec3 &dipoleJ) -> DipoleFieldPair;

} // namespace Modify::amoeba
