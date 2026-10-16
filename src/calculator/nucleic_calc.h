#pragma once
#ifndef FRAGCALCULATOR_NUCLEIC_H_
#define FRAGCALCULATOR_NUCLEIC_H_

// 核酸 EE-GMFCC 的一步计算: 只做接线与组合. 各能量项彼此独立 (term.h),
// Compute 清零 acc 后逐项 Eval 求和, 再把结果写进共享内存.
// energy 与 forces 就是共享内存里的那两处. forces 可以和 positions 是同一块,
// 所以必须先读完坐标再写. 计算器不碰通道本身.

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "calculator/term.h"
#include "calculator/term_deduct.h"
#include "calculator/term_ml.h"

#include "fragment/nucleic.h"

class NucleicCalculator {
  public:
    NucleicCalculator(const NucleicFragment &fragment,
                      const nonbonded::NonbondedMatrix &matrix,
                      nonbonded::NonbondedMethod method, double cutoff,
                      ModelKind model_kind, const std::string &model_path,
                      const std::string &device, const std::string &precision,
                      int batch_size);

    auto Compute(const double *positions, const double *box9, bool want_energy,
                 bool want_forces, double *energy, double *forces) -> void;

    [[nodiscard]] auto r_max() const -> double { return ml_term->r_max(); }
    [[nodiscard]] auto model_atoms() const -> std::size_t {
        return ml_term->model_atoms();
    }
    [[nodiscard]] auto deduct_pairs() const -> std::size_t {
        return deduct_term->pairs();
    }

  private:
    std::size_t N3{0};
    std::vector<std::unique_ptr<EnergyTerm>> terms;
    MlFragTerm *ml_term{nullptr};     // terms 里的裸指针, 供统计
    DeductTerm *deduct_term{nullptr}; // 同上
    std::vector<double> acc;          // 各项带符号力的累加缓冲
};

inline NucleicCalculator::NucleicCalculator(
    const NucleicFragment &fragment, const nonbonded::NonbondedMatrix &matrix,
    nonbonded::NonbondedMethod method, double cutoff, ModelKind model_kind,
    const std::string &model_path, const std::string &device,
    const std::string &precision, int batch_size)
    : N3(static_cast<std::size_t>(matrix.n) * 3) {

    auto builder = MakeInputBuilder(model_kind);
    builder->Build(fragment, matrix.n);

    auto ml = std::make_unique<MlFragTerm>(
        std::move(builder),
        MakeInferencer(model_kind, model_path, device, precision, batch_size));
    ml_term = ml.get();
    terms.push_back(std::move(ml));

    auto dt = std::make_unique<DeductTerm>(fragment.deduct_i, fragment.deduct_j,
                                           matrix, method, cutoff);
    deduct_term = dt.get();
    terms.push_back(std::move(dt));

    acc.assign(N3, 0.0);
}

inline auto NucleicCalculator::Compute(const double *positions,
                                       const double *box9, bool want_energy,
                                       bool want_forces, double *energy,
                                       double *forces) -> void {
    (void)box9;

    if (want_forces) { std::fill(acc.begin(), acc.end(), 0.0); }

    double total = 0.0;
    for (auto &term : terms) {
        total += term->Eval(positions, want_forces, acc.data());
    }

    *energy = want_energy ? total : 0.0;
    if (!want_forces) { return; }
    std::copy(acc.begin(), acc.end(), forces);
}

#endif // FRAGCALCULATOR_NUCLEIC_H_
