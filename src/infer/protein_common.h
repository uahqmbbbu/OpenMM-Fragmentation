#pragma once

// 两个蛋白片段推理 client 共用的部分：client-protein-torch（基础版，每种
// Amino 一个原模型，逐类调用）与 client-protein-merged（加速版，21 类合成的
// 一个网络）。包括输入检查、元素序号、模型目录约定与结果的单位换算。
//
// 模型目录沿用合作方发布的结构：<目录>/<名称>/lammps-infer.pt，名称为
// ACE-NME、ALA、…、VAL（重叠片段的目录名用连字符）。
//
// 模型约定（与 LAMMPS FRAGPROTEIN 训练所用的一致）：
//   输入 coordinate（Angstrom）、atomic_number（元素序号 H/C/N/O/S = 0…4，
//   不是原子序数）、idx_i/idx_j（同一片段内截断半径内的有序原子对）
//   输出能量（eV）与力 = -dE/dcoordinate（eV/Angstrom）。
//   旧模型集（<名称>.pt 平铺在一个目录）中 ACE_NME 输出 Hartree，不能再用

#include <cstdint>
#include <string>

#include "fragment/protein_residues.h"
#include "infer/io_model.h"

#include <c10/core/ScalarType.h>

namespace protein_infer {

// "fp32" / "fp64"（不区分大小写，也接受 float32 / float64）；who 为报错前缀
auto ParsePrecision(const std::string &precision, const std::string &who)
    -> c10::ScalarType;

// 模型的元素序号：H/C/N/O/S 依次为 0…4，其余元素返回 -1
auto SpeciesOf(int z) -> int;

// 该类片段应有的原子数（残基原子加两端封端原子）
auto ExpectedAtoms(int kind) -> std::int64_t;

// 原模型文件 <prefix>/<名称>/lammps-infer.pt
auto ModelPath(const std::string &prefix, Amino amino) -> std::string;

// 检查 ptr/kind/z/positions 的长度一致、类别合法、各片段原子数与类别相符
// （不符说明片段不是蛋白分块的结果，例如核酸片段）
auto CheckInput(const ModelInput &input, const std::string &who) -> void;

// 把片段 frag 的能量（eV）与力（eV/Angstrom，按片段内原子顺序）换算成
// kJ/mol 与 kJ/mol/nm 写入 output
auto StoreFragment(const ModelInput &input, std::int64_t frag, double energy,
                   const double *forces, ModelOutput &output) -> void;

} // namespace protein_infer
