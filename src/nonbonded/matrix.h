#ifndef NONBONDED_MATRIX_H_
#define NONBONDED_MATRIX_H_

// 由 Topology 填充非键系数矩阵. 对势本身在 calc.h.
// 矩阵维度为 necessary_n. main 侧 charge/sigma/epsilon 长度是 n,
// client 反序列化后这三段正好是前缀, 两种布局都能填.
// 前缀外的 exception 忽略.
//
// 单位与 OpenMM 一致: 电荷 e, σ nm, ε kJ/mol.
// 组合规则是 Lorentz-Berthelot (OpenMM 默认):
//   ε_ij = sqrt(ε_i ε_j),  σ_ij = (σ_i + σ_j) / 2
// exception 直接覆盖该对的 q_i*q_j、ε、σ (1-4 缩放和排除已经写在
// Topology::expair_* 里, 不再做组合).

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "topology/topology.h"
#include "unit.h"

namespace nonbonded {

// 行主序, (i, j) 与 (j, i) 相同. n == Topology::necessary_n.
// 对角线会写入, 但不参与对势 (r = 0).
struct NonbondedMatrix {
    int n{0};
    std::vector<double> qq;
    std::vector<double> lj1;
    std::vector<double> lj2;
    std::vector<double> lj3;
    std::vector<double> lj4;

    [[nodiscard]] auto Index(int i, int j) const -> std::size_t {
        return static_cast<std::size_t>(i) * static_cast<std::size_t>(n) +
               static_cast<std::size_t>(j);
    }
};

namespace internal {

inline auto StoreSymmetric(std::vector<double> &table, std::size_t n,
                           std::size_t i, std::size_t j, double value) -> void {
    table[i * n + j] = value;
    if (i != j) { table[j * n + i] = value; }
}

inline auto CheckedPrefix(const Topology &topo) -> int {

    const int n = topo.necessary_n;
    if (topo.n <= 0 || n <= 0 || n > topo.n) {
        throw std::runtime_error(
            "BuildNonbondedMatrix: necessary_n out of range");
    }

    const auto need = static_cast<std::size_t>(n);
    if (topo.charge.size() < need || topo.sigma.size() < need ||
        topo.epsilon.size() < need) {
        throw std::runtime_error(
            "BuildNonbondedMatrix: per-atom parameters shorter than "
            "necessary_n");
    }

    const auto nexp = topo.expair.size();
    if (topo.expair_charge_prod.size() != nexp ||
        topo.expair_epsilon.size() != nexp ||
        topo.expair_sigma.size() != nexp) {
        throw std::runtime_error(
            "BuildNonbondedMatrix: inconsistent exception arrays");
    }

    if (need > std::numeric_limits<std::size_t>::max() / need) {
        throw std::runtime_error("BuildNonbondedMatrix: matrix too large");
    }
    return n;
}

// Fill* 只能写已经按 necessary_n 分配好的矩阵.
inline auto PreparedWidth(const NonbondedMatrix &mat, const Topology &topo)
    -> std::size_t {
    const int n = CheckedPrefix(topo);
    if (mat.n != n) {
        throw std::runtime_error(
            "BuildNonbondedMatrix: matrix width does not match necessary_n");
    }

    const auto width = static_cast<std::size_t>(n);
    const auto nn = width * width;
    if (mat.qq.size() != nn || mat.lj1.size() != nn || mat.lj2.size() != nn ||
        mat.lj3.size() != nn || mat.lj4.size() != nn) {
        throw std::runtime_error(
            "BuildNonbondedMatrix: matrix storage is not allocated");
    }
    return width;
}

} // namespace internal

// 用前缀上的电荷填 qq, 再用 exception 的 charge_prod 覆盖.
// mat 必须已按 topo.necessary_n 分配, BuildNonbondedMatrix 会做这件事.
inline auto FillCoulomb(NonbondedMatrix &mat, const Topology &topo) -> void {
    const auto n = internal::PreparedWidth(mat, topo);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i; j < n; ++j) {
            // 原子单位 qi*qj/r_bohr 换到 kJ/mol、r 用 nm
            const double value = topo.charge[i] * topo.charge[j] *
                                 unit::HATREE2KJ / unit::NANOMETER2BOHR;
            internal::StoreSymmetric(mat.qq, n, i, j, value);
        }
    }

    for (std::size_t e = 0; e < topo.expair.size(); ++e) {
        const int p1 = topo.expair[e][0];
        const int p2 = topo.expair[e][1];
        if (p1 < 0 || p2 < 0) {
            throw std::runtime_error(
                "BuildNonbondedMatrix: negative exception index");
        }
        if (p1 >= mat.n || p2 >= mat.n) { continue; }

        // charge_prod 已经是 q_i*q_j (含 1-4 缩放)
        const double value =
            topo.expair_charge_prod[e] * unit::HATREE2KJ / unit::NANOMETER2BOHR;
        internal::StoreSymmetric(mat.qq, n, static_cast<std::size_t>(p1),
                                 static_cast<std::size_t>(p2), value);
    }
}

// 用 Lorentz-Berthelot 填 lj1..lj4, 再用 exception 的 ε/σ 覆盖.
// mat 必须已按 topo.necessary_n 分配, BuildNonbondedMatrix 会做这件事.
inline auto FillLj(NonbondedMatrix &mat, const Topology &topo) -> void {
    const auto n = internal::PreparedWidth(mat, topo);

    // lj1, lj2 是力的系数, lj3, lj4 是能量的系数. 见 calc.h.
    struct LjTerm {
        double lj1{0.0};
        double lj2{0.0};
        double lj3{0.0};
        double lj4{0.0};
    };
    auto LjFromParameters = [](double epsilon, double sigma) -> LjTerm {
        const double sigma2 = sigma * sigma;
        const double sigma6 = sigma2 * sigma2 * sigma2;
        const double sigma12 = sigma6 * sigma6;
        LjTerm term;
        term.lj3 = 4.0 * epsilon * sigma12;
        term.lj4 = 4.0 * epsilon * sigma6;
        term.lj1 = 24.0 * 2.0 * epsilon * sigma12;
        term.lj2 = 24.0 * epsilon * sigma6;
        return term;
    };

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i; j < n; ++j) {
            const double epsilon = std::sqrt(topo.epsilon[i] * topo.epsilon[j]);
            const double sigma = 0.5 * (topo.sigma[i] + topo.sigma[j]);

            const LjTerm term = LjFromParameters(epsilon, sigma);
            internal::StoreSymmetric(mat.lj1, n, i, j, term.lj1);
            internal::StoreSymmetric(mat.lj2, n, i, j, term.lj2);
            internal::StoreSymmetric(mat.lj3, n, i, j, term.lj3);
            internal::StoreSymmetric(mat.lj4, n, i, j, term.lj4);
        }
    }

    for (std::size_t e = 0; e < topo.expair.size(); ++e) {
        const int p1 = topo.expair[e][0];
        const int p2 = topo.expair[e][1];
        if (p1 < 0 || p2 < 0) {
            throw std::runtime_error(
                "BuildNonbondedMatrix: negative exception index");
        }
        if (p1 >= mat.n || p2 >= mat.n) { continue; }

        const LjTerm term =
            LjFromParameters(topo.expair_epsilon[e], topo.expair_sigma[e]);
        const auto i = static_cast<std::size_t>(p1);
        const auto j = static_cast<std::size_t>(p2);
        internal::StoreSymmetric(mat.lj1, n, i, j, term.lj1);
        internal::StoreSymmetric(mat.lj2, n, i, j, term.lj2);
        internal::StoreSymmetric(mat.lj3, n, i, j, term.lj3);
        internal::StoreSymmetric(mat.lj4, n, i, j, term.lj4);
    }
}

inline auto BuildNonbondedMatrix(const Topology &topo) -> NonbondedMatrix {
    const int n = internal::CheckedPrefix(topo);
    const auto nn = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);

    NonbondedMatrix mat;
    mat.n = n;
    mat.qq.assign(nn, 0.0);
    mat.lj1.assign(nn, 0.0);
    mat.lj2.assign(nn, 0.0);
    mat.lj3.assign(nn, 0.0);
    mat.lj4.assign(nn, 0.0);
    FillCoulomb(mat, topo);
    FillLj(mat, topo);
    return mat;
}

} // namespace nonbonded

#endif // NONBONDED_MATRIX_H_
