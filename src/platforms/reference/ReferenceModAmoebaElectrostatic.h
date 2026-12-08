#pragma once

#include "ReferenceModAmoebaTypes.h"

namespace Modify::amoeba {

// 单对 permanent multipole + 诱导偶极静电作用（非周期、无截断），同时给出
// 双方永久多极在对方处的场。只含永久–永久与永久–诱导作用，诱导偶极之间的
// 作用见 ComputeInducedDipolePairForce。mScale 只缩放永久–永久项（与 OpenMM
// 的 mScale 相同），永久–诱导项与永久场不缩放
auto ComputeMultipolePair(const LabMultipole &i, const LabMultipole &j,
                          double mScale = 1.0) -> MultipolePairResult;

// 单对偶极场：dipoleJ 在 i 处、dipoleI 在 j 处的 Thole 阻尼场（含库仑常数），
// 阻尼与 OpenMM 原生诱导场一致，供 mutual SCF 计算 T nu
auto ComputeDipoleFieldPair(const LabMultipole &i, const LabMultipole &j,
                            const OpenMM::Vec3 &dipoleI,
                            const OpenMM::Vec3 &dipoleJ) -> DipoleFieldPair;

// 单对诱导偶极之间的作用 E_dd = -nu_i·T_ij·nu_j（T_ij 与
// ComputeDipoleFieldPair 相同）在固定 nu 下对坐标的负梯度，nu 取自
// LabMultipole::induced_dipole。只给出力：这部分能量已含在
// -nu·G / 2 - nu·r / 2 中，调用方不得再计入
auto ComputeInducedDipolePairForce(const LabMultipole &i, const LabMultipole &j)
    -> InducedDipolePairForce;

} // namespace Modify::amoeba
