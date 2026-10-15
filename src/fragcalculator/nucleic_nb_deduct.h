#pragma once
#include "fragment/basic.h"
#ifndef FRAGCALCULATOR_NUCLEIC_NB_DEDUCT_H_
#define FRAGCALCULATOR_NUCLEIC_NB_DEDUCT_H_

// 要扣掉的经典原子对.
// 与蛋白 calculator 的 interaction 同一算法, 也是核酸 EE-GMFCC 扣除名单的来源:
//   每个碎片里的实原子两两成对, 按碎片符号 (+1 主体 / -1 重叠) 累加.
//   净计数正好为 1 的对才扣一次. 帽氢不进这个名单.
// 核酸三联体减相邻二联体之后, 这批对就是残基内部以及相隔 1、2 个残基的对;
// 更远的对净计数为 0, 留给经典非键.
// 参数从 NonbondedMatrix 抽出, 1-4 缩放和排除已经写在矩阵里.

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fragment/nucleic.h"
#include "nonbonded/matrix.h"

// i/j 与五组参数等长. i < j, 都是前缀里的全局原子序号.
struct DeductPairs {
    std::vector<int> i;
    std::vector<int> j;
    std::vector<double> qq;
    std::vector<double> lj1;
    std::vector<double> lj2;
    std::vector<double> lj3;
    std::vector<double> lj4;
};

inline auto BuildNucleicDeductPairs(const NucleicFragment &fragment,
                                    const nonbonded::NonbondedMatrix &matrix,
                                    int num_atoms) -> DeductPairs {
    std::map<std::pair<int, int>, int> cover;

    for (const auto &frag : fragment.frags) {
        const auto &atoms = frag.atoms;
        if (atoms.size() < 2) { continue; }
        for (std::size_t a = 0; a + 1 < atoms.size(); ++a) {
            for (std::size_t b = a + 1; b < atoms.size(); ++b) {
                if (atoms[a] == atoms[b]) { continue; }
                const auto [lo, hi] = std::minmax(atoms[a], atoms[b]);
                int sign = frag.type == FragmentType::CHAIN_OVERLAP ? -1 : 1;
                cover[{lo, hi}] += sign;
            }
        }
    }

    using std::to_string;

    DeductPairs pairs;
    for (const auto &[ij, count] : cover) {
        if (count == 0) { continue; }
        if (count > 1) {
            throw std::runtime_error(
                "NucleicCalculator: invalid interaction pair " +
                to_string(ij.first) + ", " + to_string(ij.second));
        }

        const int p1 = ij.first;
        const int p2 = ij.second;
        if (p1 < 0 || p2 < 0 || p1 >= num_atoms || p2 >= num_atoms) {
            throw std::runtime_error("NucleicCalculator: invalid deduct pair " +
                                     to_string(p1) + ", " + to_string(p2));
        }
        const auto idx = matrix.Index(p1, p2);
        pairs.i.push_back(p1);
        pairs.j.push_back(p2);
        pairs.qq.push_back(matrix.qq[idx]);
        pairs.lj1.push_back(matrix.lj1[idx]);
        pairs.lj2.push_back(matrix.lj2[idx]);
        pairs.lj3.push_back(matrix.lj3[idx]);
        pairs.lj4.push_back(matrix.lj4[idx]);
    }
    return pairs;
}

#endif // FRAGCALCULATOR_NUCLEIC_NB_DEDUCT_H_
