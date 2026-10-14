#ifndef NONBONDED_CALC_H_
#define NONBONDED_CALC_H_

// 非键对势. 不读 Topology, 系数由调用方传入, 或事先用 matrix.h 填好.
//
// Power 是输入的次数, 传入的量是 r^Power (r 的单位是 nm):
//   正: r, r^2, r^6
//   负: 1/r, 1/r^2, 1/r^6
// ComputeCoulomb 支持 ±1, ±2. ComputeVdwl 支持 ±1, ±2, ±6.
// 同一对距离上, 正次幂和对应的负次幂结果相同.
//
// ComputeCoulomb / ComputeVdwl 返回 {能量, f}, F_i = f * r_ij / r^2,
// r_ij = r_i - r_j. f 本身不含 1/r^2.
// ComputePair* 与 EvalPair 返回的 fpair 已经乘过 1/r^2:
//   F_i = fpair * r_ij,  F_j = -F_i
// 不做周期最小镜像. qq 需已乘 unit::HATREE2KJ / unit::NANOMETER2BOHR.
//
// E_coul = qq / r
// E_vdw  = lj3/r^12 - lj4/r^6
// lj3 = 4 ε σ^12, lj4 = 4 ε σ^6, lj1 = 48 ε σ^12, lj2 = 24 ε σ^6

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace nonbonded {

template <int Power>
inline auto ComputeCoulomb(double rpow, double qq) -> std::array<double, 2> {
    static_assert(Power == -2 || Power == -1 || Power == 1 || Power == 2,
                  "ComputeCoulomb supports power -2, -1, 1, or 2");

    double rinv;
    if constexpr (Power == -1) {
        rinv = rpow;
    } else if constexpr (Power == -2) {
        rinv = std::sqrt(rpow);
    } else if constexpr (Power == 1) {
        rinv = 1.0 / rpow;
    } else {
        rinv = 1.0 / std::sqrt(rpow);
    }
    const double energy = qq * rinv;
    return {energy, energy};
}

template <int Power>
inline auto ComputeVdwl(double rpow, double lj1, double lj2, double lj3,
                        double lj4) -> std::array<double, 2> {
    static_assert(Power == -6 || Power == -2 || Power == -1 || Power == 1 ||
                      Power == 2 || Power == 6,
                  "ComputeVdwl supports power -6, -2, -1, 1, 2, or 6");

    double r6inv;
    if constexpr (Power == -1) {
        const double r2inv = rpow * rpow;
        r6inv = r2inv * r2inv * r2inv;
    } else if constexpr (Power == -2) {
        r6inv = rpow * rpow * rpow;
    } else if constexpr (Power == -6) {
        r6inv = rpow;
    } else if constexpr (Power == 1) {
        const double r2 = rpow * rpow;
        r6inv = 1.0 / (r2 * r2 * r2);
    } else if constexpr (Power == 2) {
        r6inv = 1.0 / (rpow * rpow * rpow);
    } else {
        r6inv = 1.0 / rpow;
    }
    const double energy = r6inv * (lj3 * r6inv - lj4);
    const double force = r6inv * (lj1 * r6inv - lj2);
    return {energy, force};
}

// 第二分量是 fpair, F_i = fpair * r_ij. cutsq 只在截断版本里使用.
using PairFunction = std::array<double, 2> (*)(double, double, double, double,
                                               double, double, double);
// 输出为epair + 需乘上对应方向分量的fpair，示例
//    const auto [epair, fpair] = PairFunction(...)
//    const double fxi = fpair * dx;
//    const double fyi = fpair * dy;
//    const double fzi = fpair * dz;
//    const std::vector<double> forces_ = {fxi, fyi, fzi, -fxi, -fyi, -fzi};

// 无截断: 全 1/r 库仑 + 全 vdw. rsq 不得为 0.
inline auto ComputePairAll(double rsq, double /*cutsq*/, double qq, double lj1,
                           double lj2, double lj3, double lj4)
    -> std::array<double, 2> {
    const double r2inv = 1.0 / rsq;
    const auto coul = ComputeCoulomb<-2>(r2inv, qq);
    const auto vdwl = ComputeVdwl<-2>(r2inv, lj1, lj2, lj3, lj4);
    return {coul[0] + vdwl[0], (coul[1] + vdwl[1]) * r2inv};
}

// 硬截断. rsq >= cutsq 时能量和力都是 0.
inline auto ComputePairCutoff(double rsq, double cutsq, double qq, double lj1,
                              double lj2, double lj3, double lj4)
    -> std::array<double, 2> {
    if (rsq >= cutsq) { return {0.0, 0.0}; }
    const double r2inv = 1.0 / rsq;
    const auto coul = ComputeCoulomb<-2>(r2inv, qq);
    const auto vdwl = ComputeVdwl<-2>(r2inv, lj1, lj2, lj3, lj4);
    return {coul[0] + vdwl[0], (coul[1] + vdwl[1]) * r2inv};
}

// Ewald/PME 下仍扣经典 1/r 库仑, 不展开实空间 erfc.
// LJ 只在截断距离内计算.
inline auto ComputePairEwaldPme(double rsq, double cutsq, double qq, double lj1,
                                double lj2, double lj3, double lj4)
    -> std::array<double, 2> {
    const double r2inv = 1.0 / rsq;
    const auto coul = ComputeCoulomb<-2>(r2inv, qq);

    double energy = coul[0];
    double force = coul[1];
    if (rsq < cutsq) {
        const auto vdwl = ComputeVdwl<-2>(r2inv, lj1, lj2, lj3, lj4);
        energy += vdwl[0];
        force += vdwl[1];
    }
    return {energy, force * r2inv};
}

// 数值与 OpenMM::NonbondedForce::NonbondedMethod 对齐.
enum class NonbondedMethod : std::uint8_t {
    NoCutoff = 0,
    CutoffNonPeriodic = 1,
    CutoffPeriodic = 2,
    Ewald = 3,
    PME = 4,
    LJPME = 5
};

inline auto ParseNonbondedMethod(std::string name) -> NonbondedMethod {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (name == "nocutoff") { return NonbondedMethod::NoCutoff; }
    if (name == "cutoffnonperiodic") {
        return NonbondedMethod::CutoffNonPeriodic;
    }
    if (name == "cutoffperiodic") { return NonbondedMethod::CutoffPeriodic; }
    if (name == "ewald") { return NonbondedMethod::Ewald; }
    if (name == "pme") { return NonbondedMethod::PME; }
    if (name == "ljpme") { return NonbondedMethod::LJPME; }
    throw std::runtime_error("ParseNonbondedMethod: unknown method: " + name);
}

inline auto SelectPairFunction(NonbondedMethod method) -> PairFunction {
    switch (method) {
    case NonbondedMethod::NoCutoff:
    case NonbondedMethod::LJPME:
        return ComputePairAll;
    case NonbondedMethod::CutoffNonPeriodic:
    case NonbondedMethod::CutoffPeriodic:
        return ComputePairCutoff;
    case NonbondedMethod::Ewald:
    case NonbondedMethod::PME:
        return ComputePairEwaldPme;
    }
    throw std::runtime_error("SelectPairFunction: unknown nonbonded method");
}

} // namespace nonbonded

#endif // NONBONDED_CALC_H_
