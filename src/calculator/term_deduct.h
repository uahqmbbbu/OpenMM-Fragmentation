#pragma once
#ifndef FRAGCALCULATOR_DEDUCT_TERM_H_
#define FRAGCALCULATOR_DEDUCT_TERM_H_

// 经典扣除项: 分块组合里净计数不为 0 的实原子对 (由 Fragment 产出),
// 从模型结果里扣掉, 故 Eval 返回负的能量、累加负的力.
// 构造时按原子对从 NonbondedMatrix 抽出五组参数, 越界在这里核对;
// 1-4 缩放和排除已经写在矩阵里.

#include <stdexcept>
#include <string>
#include <vector>

#include "calculator/term.h"
#include "nonbonded/calc.h"
#include "nonbonded/matrix.h"
#include "util.h"

class DeductTerm : public EnergyTerm {
  public:
    DeductTerm(const std::vector<int> &di, const std::vector<int> &dj,
               const nonbonded::NonbondedMatrix &matrix,
               nonbonded::NonbondedMethod method, double cutoff)
        : pair_fn(nonbonded::SelectPairFunction(method)),
          cutsq(cutoff * cutoff) {
        if (di.size() != dj.size()) {
            throw std::runtime_error("DeductTerm: pair lists differ in length");
        }

        const std::size_t npair = di.size();
        i.reserve(npair);
        j.reserve(npair);
        qq.reserve(npair);
        lj1.reserve(npair);
        lj2.reserve(npair);
        lj3.reserve(npair);
        lj4.reserve(npair);

        for (std::size_t k = 0; k < npair; ++k) {
            const int p1 = di[k];
            const int p2 = dj[k];

            if (p1 < 0 || p2 < 0 || p1 >= matrix.n || p2 >= matrix.n) {
                throw std::runtime_error("DeductTerm: invalid deduct pair " +
                                         std::to_string(p1) + ", " +
                                         std::to_string(p2));
            }

            const auto idx = matrix.Index(p1, p2);
            i.push_back(p1);
            j.push_back(p2);
            qq.push_back(matrix.qq[idx]);
            lj1.push_back(matrix.lj1[idx]);
            lj2.push_back(matrix.lj2[idx]);
            lj3.push_back(matrix.lj3[idx]);
            lj4.push_back(matrix.lj4[idx]);
        }
    }

    auto Eval(const double *positions, bool want_forces, double *acc)
        -> double override {
        double energy = 0.0;
        for (std::size_t k = 0; k < i.size(); ++k) {
            const int p1 = i[k];
            const int p2 = j[k];
            const auto vi = Ptr2Vec3(positions, p1);
            const auto vj = Ptr2Vec3(positions, p2);
            const double dx = vi[0] - vj[0];
            const double dy = vi[1] - vj[1];
            const double dz = vi[2] - vj[2];
            const double rsq = dx * dx + dy * dy + dz * dz;

            const auto pair =
                pair_fn(rsq, cutsq, qq[k], lj1[k], lj2[k], lj3[k], lj4[k]);
            energy += pair[0];
            if (!want_forces) { continue; }

            const double fx = pair[1] * dx;
            const double fy = pair[1] * dy;
            const double fz = pair[1] * dz;
            AddVec3(acc, p1, -fx, -fy, -fz);
            AddVec3(acc, p2, fx, fy, fz);
        }
        return -energy;
    }

    [[nodiscard]] auto pairs() const -> std::size_t { return i.size(); }

  private:
    std::vector<int> i, j;
    std::vector<double> qq, lj1, lj2, lj3, lj4;
    nonbonded::PairFunction pair_fn{nullptr};
    double cutsq{0.0};
};

#endif // FRAGCALCULATOR_DEDUCT_TERM_H_
