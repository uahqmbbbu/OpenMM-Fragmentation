// 单对多极静电作用，移植自 OpenMM 的
// AmoebaReferenceMultipoleForce::calculateElectrostaticPairIxn
// （非周期、无 PME 版本，quasi-internal 坐标系）。
// 函数内部变量名保持与上游一致，便于逐行对照。
//
// 与上游的差异：
//   - d/p/u scale 恒为 1，m scale 由调用方给出：只处理片段间长程对，其中
//     只可能出现 1-5 原子对（见 ModAmoebaSetup 的 CovalentLookup）；
//   - 诱导偶极由调用方给出，direct 与 polar 相同（Uind == Uinp）；
//   - 不含诱导偶极之间的作用（上游的 mutual 项）：mutual 极化的偶极–偶极
//     耦合遍历全部溶质原子对，而不只是 S，由 ComputeDipoleFieldPair（SCF 的
//     场）与 ComputeInducedDipolePairForce（力）在笛卡尔坐标下单独计算；
//   - 另行输出永久多极的场（由 Vijd/Vjid 转回实验室坐标系）。

#include "ReferenceModAmoebaElectrostatic.h"
#include "unit.h"

#include <array>
#include <cmath>
#include <numbers>

namespace {
using OpenMM::Vec3;

constexpr double sqrtThree = std::numbers::sqrt3;
constexpr double sqrtFourThirds = 1.1547005383792515;
// 与 OpenMM 上游取值一致；std::numbers::inv_sqrt3 相差 1 ulp，会改变结果
// NOLINTNEXTLINE(modernize-use-std-numbers)
constexpr double sqrtOneThird = 0.5773502691896258;

auto Normalize(Vec3 &value) -> void { value /= std::sqrt(value.dot(value)); }

// 偶极与四极矩的实球谐表示，分量顺序为 (z, x, y)
struct SphericalMultipole {
    Vec3 position;
    double charge;
    std::array<double, 3> dipole;
    std::array<double, 5> quadrupole;
    double dampingFactor;
    double thole;
};

auto ToSpherical(const Modify::amoeba::LabMultipole &particle)
    -> SphericalMultipole {
    SphericalMultipole data;
    data.position = particle.position;
    data.charge = particle.multipole.charge;
    data.dampingFactor = particle.damping_factor;
    data.thole = particle.thole;
    const auto &d = particle.multipole.dipole;
    data.dipole = {d[2], d[0], d[1]};
    const auto &q = particle.multipole.quadrupole;
    data.quadrupole = {
        3.0 * q[8], 3.0 * sqrtFourThirds * q[2], 3.0 * sqrtFourThirds * q[5],
        3.0 * sqrtOneThird * (q[0] - q[4]), 3.0 * sqrtFourThirds * q[1]};
    return data;
}

// 以 i→j 为 z 轴的 quasi-internal 坐标系旋转矩阵（球谐分量顺序）
auto formQIRotationMatrix(const Vec3 &iPosition, const Vec3 &jPosition,
                          const Vec3 &deltaR, double r,
                          double (&rotationMatrix)[3][3]) -> void {
    Vec3 vectorZ = {deltaR[0] / r, deltaR[1] / r, deltaR[2] / r};
    auto vectorX = vectorZ;
    if (iPosition[1] != jPosition[1] || iPosition[2] != jPosition[2]) {
        vectorX[0] += 1.0;
    } else {
        vectorX[1] += 1.0;
    }
    vectorX -= vectorZ * vectorZ.dot(vectorX);
    Normalize(vectorX);
    const auto vectorY = vectorZ.cross(vectorX);
    rotationMatrix[0][0] = vectorZ[2];
    rotationMatrix[0][1] = vectorZ[0];
    rotationMatrix[0][2] = vectorZ[1];
    rotationMatrix[1][0] = vectorX[2];
    rotationMatrix[1][1] = vectorX[0];
    rotationMatrix[1][2] = vectorX[1];
    rotationMatrix[2][0] = vectorY[2];
    rotationMatrix[2][1] = vectorY[0];
    rotationMatrix[2][2] = vectorY[1];
}

// 由偶极旋转矩阵 D1 构造四极矩（l = 2）的旋转矩阵 D2
auto buildSphericalQuadrupoleRotationMatrix(const double (&D1)[3][3],
                                            double (&D2)[5][5]) -> void {
    D2[0][0] = 0.5 * (3.0 * D1[0][0] * D1[0][0] - 1.0);
    D2[1][0] = sqrtThree * D1[0][0] * D1[1][0];
    D2[2][0] = sqrtThree * D1[0][0] * D1[2][0];
    D2[3][0] = 0.5 * sqrtThree * (D1[1][0] * D1[1][0] - D1[2][0] * D1[2][0]);
    D2[4][0] = sqrtThree * D1[1][0] * D1[2][0];
    D2[0][1] = sqrtThree * D1[0][0] * D1[0][1];
    D2[1][1] = D1[1][0] * D1[0][1] + D1[0][0] * D1[1][1];
    D2[2][1] = D1[2][0] * D1[0][1] + D1[0][0] * D1[2][1];
    D2[3][1] = D1[1][0] * D1[1][1] - D1[2][0] * D1[2][1];
    D2[4][1] = D1[2][0] * D1[1][1] + D1[1][0] * D1[2][1];
    D2[0][2] = sqrtThree * D1[0][0] * D1[0][2];
    D2[1][2] = D1[1][0] * D1[0][2] + D1[0][0] * D1[1][2];
    D2[2][2] = D1[2][0] * D1[0][2] + D1[0][0] * D1[2][2];
    D2[3][2] = D1[1][0] * D1[1][2] - D1[2][0] * D1[2][2];
    D2[4][2] = D1[2][0] * D1[1][2] + D1[1][0] * D1[2][2];
    D2[0][3] = 0.5 * sqrtThree * (D1[0][1] * D1[0][1] - D1[0][2] * D1[0][2]);
    D2[1][3] = D1[0][1] * D1[1][1] - D1[0][2] * D1[1][2];
    D2[2][3] = D1[0][1] * D1[2][1] - D1[0][2] * D1[2][2];
    D2[3][3] = 0.5 * (D1[1][1] * D1[1][1] - D1[2][1] * D1[2][1] -
                      D1[1][2] * D1[1][2] + D1[2][2] * D1[2][2]);
    D2[4][3] = D1[1][1] * D1[2][1] - D1[1][2] * D1[2][2];
    D2[0][4] = sqrtThree * D1[0][1] * D1[0][2];
    D2[1][4] = D1[1][1] * D1[0][2] + D1[0][1] * D1[1][2];
    D2[2][4] = D1[2][1] * D1[0][2] + D1[0][1] * D1[2][2];
    D2[3][4] = D1[1][1] * D1[1][2] - D1[2][1] * D1[2][2];
    D2[4][4] = D1[2][1] * D1[1][2] + D1[1][1] * D1[2][2];
}

// Thole 阻尼的 a u^3 与 exp(-a u^3)，u = r / (damping_i damping_j)，
// a = min(thole_i, thole_j)；ComputeMultipolePair、ComputeDipoleFieldPair 与
// ComputeInducedDipolePairForce 共用，保证 SCF 的诱导场与力的阻尼一致
struct TholeExponent {
    double au3;
    double expau3;
};

auto ComputeTholeExponent(const Modify::amoeba::LabMultipole &labI,
                          const Modify::amoeba::LabMultipole &labJ, double r)
    -> TholeExponent {
    const double dmp = labI.damping_factor * labJ.damping_factor;
    const double a = labI.thole < labJ.thole ? labI.thole : labJ.thole;
    const double u = r / dmp;
    const double au3 = std::fabs(dmp) > 1.0e-5f ? a * u * u * u : 0.0;
    const double expau3 = std::fabs(dmp) > 1.0e-5f ? std::exp(-au3) : 0.0;
    return {.au3 = au3, .expau3 = expau3};
}

} // namespace

// 偶极 d 在 r 处的阻尼场：kc / r^3 [2 d0 (d·n) n - d1 (d - (d·n) n)]，
// n = r / |r|，d0 = 1 - e (1 + 3s/2)、d1 = 1 - e 与 OpenMM 原生诱导场的
// thole_d0、thole_d1 相同（e = exp(-s)，s = a u^3）。平行分量 2 d0 = 3 l5 - l3，
// 垂直分量 -d1 = -l3，l3 = 1 - e、l5 = 1 - e (1 + s) 为 Thole 阻尼的
// lambda3、lambda5
auto Modify::amoeba::ComputeDipoleFieldPair(const LabMultipole &labI,
                                            const LabMultipole &labJ,
                                            const Vec3 &dipoleI,
                                            const Vec3 &dipoleJ)
    -> DipoleFieldPair {
    const Vec3 deltaR = labJ.position - labI.position;
    const double r = std::sqrt(deltaR.dot(deltaR));
    const Vec3 n = deltaR / r;
    const auto [au3, expau3] = ComputeTholeExponent(labI, labJ, r);
    const double thole_d0 = 1.0 - expau3 * (1.0 + 1.5 * au3);
    const double thole_d1 = 1.0 - expau3;
    const double scale = unit::INV_4PI_EPSILON0 / (r * r * r);
    const double parallel = scale * (2.0 * thole_d0 + thole_d1);
    const double perpendicular = scale * thole_d1;
    return {
        .field_i = n * (parallel * dipoleJ.dot(n)) - dipoleJ * perpendicular,
        .field_j = n * (parallel * dipoleI.dot(n)) - dipoleI * perpendicular};
}

// E_dd = -nu_i·T_ij·nu_j，T_ij nu_j 即 ComputeDipoleFieldPair 的 field_i。
// 记 R = r_j - r_i，r = |R|，n = R / r，a = nu_i，b = nu_j：
//   E_dd = -f(r) (a·R)(b·R) + g(r) (a·b)，f = 3 kc l5 / r^5，g = kc l3 / r^3，
//   dE_dd/dR = [-f'(r) (a·R)(b·R) + g'(r) (a·b)] n - f(r) [a (b·R) + b (a·R)]，
// 由 dl3/dr = 3 e s / r、dl5/dr = 3 e s^2 / r 得
//   f' = -3 kc (5 l5 - 3 e s^2) / r^6，g' = -3 kc l5 / r^4。
// force_i = dE_dd/dR，force_j = -force_i。诱导偶极没有局部坐标系，不产生力矩
auto Modify::amoeba::ComputeInducedDipolePairForce(const LabMultipole &labI,
                                                   const LabMultipole &labJ)
    -> InducedDipolePairForce {
    const Vec3 deltaR = labJ.position - labI.position;
    const double r = std::sqrt(deltaR.dot(deltaR));
    const auto [au3, expau3] = ComputeTholeExponent(labI, labJ, r);
    const double lambda5 = 1.0 - expau3 * (1.0 + au3);
    const double rInv = 1.0 / r;
    const double rInv2 = rInv * rInv;
    const double kc3 = unit::INV_4PI_EPSILON0 * rInv * rInv2; // kc / r^3
    const double f = 3.0 * kc3 * lambda5 * rInv2;
    const double df = -3.0 * kc3 * rInv2 * rInv *
                      (5.0 * lambda5 - 3.0 * expau3 * au3 * au3);
    const double dg = -3.0 * kc3 * rInv * lambda5;
    const Vec3 &a = labI.induced_dipole;
    const Vec3 &b = labJ.induced_dipole;
    const double aR = a.dot(deltaR);
    const double bR = b.dot(deltaR);
    const Vec3 gradient = deltaR * (rInv * (dg * a.dot(b) - df * aR * bR)) -
                          (a * bR + b * aR) * f;
    return {.force_i = gradient, .force_j = -gradient};
}

auto Modify::amoeba::ComputeMultipolePair(const LabMultipole &labI,
                                          const LabMultipole &labJ,
                                          double mScale)
    -> MultipolePairResult {
    const auto particleI = ToSpherical(labI);
    const auto particleJ = ToSpherical(labJ);

    const Vec3 deltaR = particleJ.position - particleI.position;
    const double r = std::sqrt(deltaR.dot(deltaR));

    double qiRotationMatrix1[3][3];
    formQIRotationMatrix(particleI.position, particleJ.position, deltaR, r,
                         qiRotationMatrix1);
    double qiRotationMatrix2[5][5];
    buildSphericalQuadrupoleRotationMatrix(qiRotationMatrix1,
                                           qiRotationMatrix2);
    double forceRotationMatrix[3][3];
    forceRotationMatrix[0][0] = qiRotationMatrix1[1][1];
    forceRotationMatrix[0][1] = qiRotationMatrix1[2][1];
    forceRotationMatrix[0][2] = qiRotationMatrix1[0][1];
    forceRotationMatrix[1][0] = qiRotationMatrix1[1][2];
    forceRotationMatrix[1][1] = qiRotationMatrix1[2][2];
    forceRotationMatrix[1][2] = qiRotationMatrix1[0][2];
    forceRotationMatrix[2][0] = qiRotationMatrix1[1][0];
    forceRotationMatrix[2][1] = qiRotationMatrix1[2][0];
    forceRotationMatrix[2][2] = qiRotationMatrix1[0][0];
    double inducedDipoleRotationMatrix[3][3];
    inducedDipoleRotationMatrix[0][0] = 0.5 * qiRotationMatrix1[0][1];
    inducedDipoleRotationMatrix[0][1] = 0.5 * qiRotationMatrix1[0][2];
    inducedDipoleRotationMatrix[0][2] = 0.5 * qiRotationMatrix1[0][0];
    inducedDipoleRotationMatrix[1][0] = 0.5 * qiRotationMatrix1[1][1];
    inducedDipoleRotationMatrix[1][1] = 0.5 * qiRotationMatrix1[1][2];
    inducedDipoleRotationMatrix[1][2] = 0.5 * qiRotationMatrix1[1][0];
    inducedDipoleRotationMatrix[2][0] = 0.5 * qiRotationMatrix1[2][1];
    inducedDipoleRotationMatrix[2][1] = 0.5 * qiRotationMatrix1[2][2];
    inducedDipoleRotationMatrix[2][2] = 0.5 * qiRotationMatrix1[2][0];

    double qiUindI[3], qiUindJ[3];
    for (int ii = 0; ii < 3; ii++) {
        double valI = 0.0;
        double valJ = 0.0;
        for (int jj = 0; jj < 3; jj++) {
            valI +=
                inducedDipoleRotationMatrix[ii][jj] * labI.induced_dipole[jj];
            valJ +=
                inducedDipoleRotationMatrix[ii][jj] * labJ.induced_dipole[jj];
        }
        qiUindI[ii] = valI;
        qiUindJ[ii] = valJ;
    }
    // direct 与 polar 诱导偶极相同
    const auto &qiUinpI = qiUindI;
    const auto &qiUinpJ = qiUindJ;

    double qiQI[9], qiQJ[9];
    qiQI[0] = particleI.charge;
    qiQJ[0] = particleJ.charge;
    for (int ii = 0; ii < 3; ii++) {
        double valI = 0.0;
        double valJ = 0.0;
        for (int jj = 0; jj < 3; jj++) {
            valI += qiRotationMatrix1[ii][jj] * particleI.dipole[jj];
            valJ += qiRotationMatrix1[ii][jj] * particleJ.dipole[jj];
        }
        qiQI[ii + 1] = valI;
        qiQJ[ii + 1] = valJ;
    }
    for (int ii = 0; ii < 5; ii++) {
        double valI = 0.0;
        double valJ = 0.0;
        for (int jj = 0; jj < 5; jj++) {
            valI += qiRotationMatrix2[ii][jj] * particleI.quadrupole[jj];
            valJ += qiRotationMatrix2[ii][jj] * particleJ.quadrupole[jj];
        }
        qiQI[ii + 4] = valI;
        qiQJ[ii + 4] = valJ;
    }

    const double qiQIX[9] = {0.0,
                             qiQI[3],
                             0.0,
                             -qiQI[1],
                             sqrtThree * qiQI[6],
                             qiQI[8],
                             -sqrtThree * qiQI[4] - qiQI[7],
                             qiQI[6],
                             -qiQI[5]};
    const double qiQIY[9] = {0.0,
                             -qiQI[2],
                             qiQI[1],
                             0.0,
                             -sqrtThree * qiQI[5],
                             sqrtThree * qiQI[4] - qiQI[7],
                             -qiQI[8],
                             qiQI[5],
                             qiQI[6]};
    const double qiQIZ[9] = {0.0,          0.0,      -qiQI[3], qiQI[2],
                             0.0,          -qiQI[6], qiQI[5],  -2.0 * qiQI[8],
                             2.0 * qiQI[7]};
    const double qiQJX[9] = {0.0,
                             qiQJ[3],
                             0.0,
                             -qiQJ[1],
                             sqrtThree * qiQJ[6],
                             qiQJ[8],
                             -sqrtThree * qiQJ[4] - qiQJ[7],
                             qiQJ[6],
                             -qiQJ[5]};
    const double qiQJY[9] = {0.0,
                             -qiQJ[2],
                             qiQJ[1],
                             0.0,
                             -sqrtThree * qiQJ[5],
                             sqrtThree * qiQJ[4] - qiQJ[7],
                             -qiQJ[8],
                             qiQJ[5],
                             qiQJ[6]};
    const double qiQJZ[9] = {0.0,          0.0,      -qiQJ[3], qiQJ[2],
                             0.0,          -qiQJ[6], qiQJ[5],  -2.0 * qiQJ[8],
                             2.0 * qiQJ[7]};

    double Vij[9], Vji[9], VjiR[9], VijR[9];
    double Vijp[3], Vijd[3], Vjip[3], Vjid[3];
    double rInvVec[7];
    const double rInv = 1.0 / r;
    rInvVec[1] = unit::INV_4PI_EPSILON0 * rInv;
    for (int i = 2; i < 7; ++i) { rInvVec[i] = rInvVec[i - 1] * rInv; }

    const auto [au3, expau3] = ComputeTholeExponent(labI, labJ, r);
    const double a2u6 = au3 * au3;
    const double a3u9 = a2u6 * au3;
    const double thole_c = 1.0 - expau3;
    const double thole_d0 = 1.0 - expau3 * (1.0 + 1.5 * au3);
    const double thole_d1 = 1.0 - expau3;
    const double thole_q0 = 1.0 - expau3 * (1.0 + au3 + a2u6);
    const double thole_q1 = 1.0 - expau3 * (1.0 + au3);
    const double dthole_c = 1.0 - expau3 * (1.0 + 1.5 * au3);
    const double dthole_d0 = 1.0 - expau3 * (1.0 + au3 + 1.5 * a2u6);
    const double dthole_d1 = 1.0 - expau3 * (1.0 + au3);
    const double dthole_q0 =
        1.0 - expau3 * (1.0 + au3 + 0.25 * a2u6 + 0.75 * a3u9);
    const double dthole_q1 = 1.0 - expau3 * (1.0 + au3 + 0.75 * a2u6);

    double ePermCoef, dPermCoef, eUIndCoef, dUIndCoef, eUInpCoef, dUInpCoef;
    ePermCoef = mScale * rInvVec[1];
    dPermCoef = -0.5 * mScale * rInvVec[2];
    Vij[0] = ePermCoef * qiQJ[0];
    Vji[0] = ePermCoef * qiQI[0];
    VijR[0] = dPermCoef * qiQJ[0];
    VjiR[0] = dPermCoef * qiQI[0];

    ePermCoef = mScale * rInvVec[2];
    eUIndCoef = rInvVec[2] * thole_c;
    eUInpCoef = rInvVec[2] * thole_c;
    dPermCoef = -mScale * rInvVec[3];
    dUIndCoef = -2.0 * rInvVec[3] * dthole_c;
    dUInpCoef = -2.0 * rInvVec[3] * dthole_c;
    Vij[0] += -(ePermCoef * qiQJ[1] + eUIndCoef * qiUindJ[0] +
                eUInpCoef * qiUinpJ[0]);
    Vji[1] = -(ePermCoef * qiQI[0]);
    VijR[0] += -(dPermCoef * qiQJ[1] + dUIndCoef * qiUindJ[0] +
                 dUInpCoef * qiUinpJ[0]);
    VjiR[1] = -(dPermCoef * qiQI[0]);
    Vjip[0] = -(eUInpCoef * qiQI[0]);
    Vjid[0] = -(eUIndCoef * qiQI[0]);
    Vij[1] = ePermCoef * qiQJ[0];
    Vji[0] +=
        ePermCoef * qiQI[1] + eUIndCoef * qiUindI[0] + eUInpCoef * qiUinpI[0];
    VijR[1] = dPermCoef * qiQJ[0];
    VjiR[0] +=
        dPermCoef * qiQI[1] + dUIndCoef * qiUindI[0] + dUInpCoef * qiUinpI[0];
    Vijp[0] = eUInpCoef * qiQJ[0];
    Vijd[0] = eUIndCoef * qiQJ[0];

    ePermCoef = -2.0 * mScale * rInvVec[3];
    eUIndCoef = -2.0 * rInvVec[3] * thole_d0;
    eUInpCoef = -2.0 * rInvVec[3] * thole_d0;
    dPermCoef = 3.0 * mScale * rInvVec[4];
    dUIndCoef = 6.0 * rInvVec[4] * dthole_d0;
    dUInpCoef = 6.0 * rInvVec[4] * dthole_d0;
    Vij[1] +=
        ePermCoef * qiQJ[1] + eUIndCoef * qiUindJ[0] + eUInpCoef * qiUinpJ[0];
    Vji[1] +=
        ePermCoef * qiQI[1] + eUIndCoef * qiUindI[0] + eUInpCoef * qiUinpI[0];
    VijR[1] +=
        dPermCoef * qiQJ[1] + dUIndCoef * qiUindJ[0] + dUInpCoef * qiUinpJ[0];
    VjiR[1] +=
        dPermCoef * qiQI[1] + dUIndCoef * qiUindI[0] + dUInpCoef * qiUinpI[0];
    Vijp[0] += eUInpCoef * qiQJ[1];
    Vijd[0] += eUIndCoef * qiQJ[1];
    Vjip[0] += eUInpCoef * qiQI[1];
    Vjid[0] += eUIndCoef * qiQI[1];

    ePermCoef = mScale * rInvVec[3];
    eUIndCoef = rInvVec[3] * thole_d1;
    eUInpCoef = rInvVec[3] * thole_d1;
    dPermCoef = -1.5 * mScale * rInvVec[4];
    dUIndCoef = -3.0 * rInvVec[4] * dthole_d1;
    dUInpCoef = -3.0 * rInvVec[4] * dthole_d1;
    Vij[2] =
        ePermCoef * qiQJ[2] + eUIndCoef * qiUindJ[1] + eUInpCoef * qiUinpJ[1];
    Vji[2] =
        ePermCoef * qiQI[2] + eUIndCoef * qiUindI[1] + eUInpCoef * qiUinpI[1];
    VijR[2] =
        dPermCoef * qiQJ[2] + dUIndCoef * qiUindJ[1] + dUInpCoef * qiUinpJ[1];
    VjiR[2] =
        dPermCoef * qiQI[2] + dUIndCoef * qiUindI[1] + dUInpCoef * qiUinpI[1];
    Vij[3] =
        ePermCoef * qiQJ[3] + eUIndCoef * qiUindJ[2] + eUInpCoef * qiUinpJ[2];
    Vji[3] =
        ePermCoef * qiQI[3] + eUIndCoef * qiUindI[2] + eUInpCoef * qiUinpI[2];
    VijR[3] =
        dPermCoef * qiQJ[3] + dUIndCoef * qiUindJ[2] + dUInpCoef * qiUinpJ[2];
    VjiR[3] =
        dPermCoef * qiQI[3] + dUIndCoef * qiUindI[2] + dUInpCoef * qiUinpI[2];
    Vijp[1] = eUInpCoef * qiQJ[2];
    Vijd[1] = eUIndCoef * qiQJ[2];
    Vjip[1] = eUInpCoef * qiQI[2];
    Vjid[1] = eUIndCoef * qiQI[2];
    Vijp[2] = eUInpCoef * qiQJ[3];
    Vijd[2] = eUIndCoef * qiQJ[3];
    Vjip[2] = eUInpCoef * qiQI[3];
    Vjid[2] = eUIndCoef * qiQI[3];

    ePermCoef = mScale * rInvVec[3];
    dPermCoef = -1.5 * mScale * rInvVec[4];
    Vij[0] += ePermCoef * qiQJ[4];
    Vji[4] = ePermCoef * qiQI[0];
    VijR[0] += dPermCoef * qiQJ[4];
    VjiR[4] = dPermCoef * qiQI[0];
    Vij[4] = ePermCoef * qiQJ[0];
    Vji[0] += ePermCoef * qiQI[4];
    VijR[4] = dPermCoef * qiQJ[0];
    VjiR[0] += dPermCoef * qiQI[4];

    ePermCoef = mScale * rInvVec[4] * 3.0;
    eUIndCoef = rInvVec[4] * 3.0 * thole_q0;
    eUInpCoef = rInvVec[4] * 3.0 * thole_q0;
    dPermCoef = -6.0 * mScale * rInvVec[5];
    dUIndCoef = -12.0 * rInvVec[5] * dthole_q0;
    dUInpCoef = -12.0 * rInvVec[5] * dthole_q0;
    Vij[1] += ePermCoef * qiQJ[4];
    Vji[4] +=
        ePermCoef * qiQI[1] + eUIndCoef * qiUindI[0] + eUInpCoef * qiUinpI[0];
    VijR[1] += dPermCoef * qiQJ[4];
    VjiR[4] +=
        dPermCoef * qiQI[1] + dUIndCoef * qiUindI[0] + dUInpCoef * qiUinpI[0];
    Vijp[0] += eUInpCoef * qiQJ[4];
    Vijd[0] += eUIndCoef * qiQJ[4];
    Vij[4] += -(ePermCoef * qiQJ[1] + eUIndCoef * qiUindJ[0] +
                eUInpCoef * qiUinpJ[0]);
    Vji[1] += -(ePermCoef * qiQI[4]);
    VijR[4] += -(dPermCoef * qiQJ[1] + dUIndCoef * qiUindJ[0] +
                 dUInpCoef * qiUinpJ[0]);
    VjiR[1] += -(dPermCoef * qiQI[4]);
    Vjip[0] += -(eUInpCoef * qiQI[4]);
    Vjid[0] += -(eUIndCoef * qiQI[4]);

    ePermCoef = -sqrtThree * mScale * rInvVec[4];
    eUIndCoef = -sqrtThree * rInvVec[4] * thole_q1;
    eUInpCoef = -sqrtThree * rInvVec[4] * thole_q1;
    dPermCoef = 2.0 * sqrtThree * mScale * rInvVec[5];
    dUIndCoef = 4.0 * sqrtThree * rInvVec[5] * dthole_q1;
    dUInpCoef = 4.0 * sqrtThree * rInvVec[5] * dthole_q1;
    Vij[2] += ePermCoef * qiQJ[5];
    Vji[5] =
        ePermCoef * qiQI[2] + eUIndCoef * qiUindI[1] + eUInpCoef * qiUinpI[1];
    VijR[2] += dPermCoef * qiQJ[5];
    VjiR[5] =
        dPermCoef * qiQI[2] + dUIndCoef * qiUindI[1] + dUInpCoef * qiUinpI[1];
    Vij[3] += ePermCoef * qiQJ[6];
    Vji[6] =
        ePermCoef * qiQI[3] + eUIndCoef * qiUindI[2] + eUInpCoef * qiUinpI[2];
    VijR[3] += dPermCoef * qiQJ[6];
    VjiR[6] =
        dPermCoef * qiQI[3] + dUIndCoef * qiUindI[2] + dUInpCoef * qiUinpI[2];
    Vijp[1] += eUInpCoef * qiQJ[5];
    Vijd[1] += eUIndCoef * qiQJ[5];
    Vijp[2] += eUInpCoef * qiQJ[6];
    Vijd[2] += eUIndCoef * qiQJ[6];
    Vij[5] = -(ePermCoef * qiQJ[2] + eUIndCoef * qiUindJ[1] +
               eUInpCoef * qiUinpJ[1]);
    Vji[2] += -(ePermCoef * qiQI[5]);
    VijR[5] = -(dPermCoef * qiQJ[2] + dUIndCoef * qiUindJ[1] +
                dUInpCoef * qiUinpJ[1]);
    VjiR[2] += -(dPermCoef * qiQI[5]);
    Vij[6] = -(ePermCoef * qiQJ[3] + eUIndCoef * qiUindJ[2] +
               eUInpCoef * qiUinpJ[2]);
    Vji[3] += -(ePermCoef * qiQI[6]);
    VijR[6] = -(dPermCoef * qiQJ[3] + dUIndCoef * qiUindJ[2] +
                dUInpCoef * qiUinpJ[2]);
    VjiR[3] += -(dPermCoef * qiQI[6]);
    Vjip[1] += -(eUInpCoef * qiQI[5]);
    Vjid[1] += -(eUIndCoef * qiQI[5]);
    Vjip[2] += -(eUInpCoef * qiQI[6]);
    Vjid[2] += -(eUIndCoef * qiQI[6]);

    ePermCoef = 6.0 * mScale * rInvVec[5];
    dPermCoef = -15.0 * mScale * rInvVec[6];
    Vij[4] += ePermCoef * qiQJ[4];
    Vji[4] += ePermCoef * qiQI[4];
    VijR[4] += dPermCoef * qiQJ[4];
    VjiR[4] += dPermCoef * qiQI[4];
    ePermCoef = -4.0 * mScale * rInvVec[5];
    dPermCoef = 10.0 * mScale * rInvVec[6];
    Vij[5] += ePermCoef * qiQJ[5];
    Vji[5] += ePermCoef * qiQI[5];
    VijR[5] += dPermCoef * qiQJ[5];
    VjiR[5] += dPermCoef * qiQI[5];
    Vij[6] += ePermCoef * qiQJ[6];
    Vji[6] += ePermCoef * qiQI[6];
    VijR[6] += dPermCoef * qiQJ[6];
    VjiR[6] += dPermCoef * qiQI[6];
    ePermCoef = mScale * rInvVec[5];
    dPermCoef = -2.5 * mScale * rInvVec[6];
    Vij[7] = ePermCoef * qiQJ[7];
    Vji[7] = ePermCoef * qiQI[7];
    VijR[7] = dPermCoef * qiQJ[7];
    VjiR[7] = dPermCoef * qiQI[7];
    Vij[8] = ePermCoef * qiQJ[8];
    Vji[8] = ePermCoef * qiQI[8];
    VijR[8] = dPermCoef * qiQJ[8];
    VjiR[8] = dPermCoef * qiQI[8];

    double energy = 0.5 * (qiQI[0] * Vij[0] + qiQJ[0] * Vji[0]);
    double fIZ = qiQI[0] * VijR[0];
    double fJZ = qiQJ[0] * VjiR[0];
    double EIX = 0.0, EIY = 0.0, EIZ = 0.0, EJX = 0.0, EJY = 0.0, EJZ = 0.0;
    for (int i = 1; i < 9; ++i) {
        energy += 0.5 * (qiQI[i] * Vij[i] + qiQJ[i] * Vji[i]);
        fIZ += qiQI[i] * VijR[i];
        fJZ += qiQJ[i] * VjiR[i];
        EIX += qiQIX[i] * Vij[i];
        EIY += qiQIY[i] * Vij[i];
        EIZ += qiQIZ[i] * Vij[i];
        EJX += qiQJX[i] * Vji[i];
        EJY += qiQJY[i] * Vji[i];
        EJZ += qiQJZ[i] * Vji[i];
    }

    double iEIX = qiUinpI[2] * Vijp[0] + qiUindI[2] * Vijd[0] -
                  qiUinpI[0] * Vijp[2] - qiUindI[0] * Vijd[2];
    double iEJX = qiUinpJ[2] * Vjip[0] + qiUindJ[2] * Vjid[0] -
                  qiUinpJ[0] * Vjip[2] - qiUindJ[0] * Vjid[2];
    double iEIY = qiUinpI[0] * Vijp[1] + qiUindI[0] * Vijd[1] -
                  qiUinpI[1] * Vijp[0] - qiUindI[1] * Vijd[0];
    double iEJY = qiUinpJ[0] * Vjip[1] + qiUindJ[0] * Vjid[1] -
                  qiUinpJ[1] * Vjip[0] - qiUindJ[1] * Vjid[0];

    const double qiForce[3] = {rInv * (EIY + EJY + iEIY + iEJY),
                               -rInv * (EIX + EJX + iEIX + iEJX), -(fJZ + fIZ)};
    const double qiTorqueI[3] = {-EIX, -EIY, -EIZ};
    const double qiTorqueJ[3] = {-EJX, -EJY, -EJZ};

    MultipolePairResult result;
    result.energy = energy;
    for (int ii = 0; ii < 3; ii++) {
        double forceVal = 0.0;
        double torqueIVal = 0.0;
        double torqueJVal = 0.0;
        for (int jj = 0; jj < 3; jj++) {
            forceVal += forceRotationMatrix[ii][jj] * qiForce[jj];
            torqueIVal += forceRotationMatrix[ii][jj] * qiTorqueI[jj];
            torqueJVal += forceRotationMatrix[ii][jj] * qiTorqueJ[jj];
        }
        result.torque_i[ii] = torqueIVal;
        result.torque_j[ii] = torqueJVal;
        result.force_i[ii] = -forceVal;
        result.force_j[ii] = forceVal;
    }
    // perm–ind 能量为 sum_m qiUindI[m] Vijd[m] + (J)，qiUind = R mu / 2，
    // R[m][k] = qiRotationMatrix1[m][perm(k)]，perm = (1, 2, 0)；
    // 故 field = -2 dE/dmu = -R^T Vijd
    constexpr int perm[3] = {1, 2, 0};
    for (int k = 0; k < 3; ++k) {
        double fieldI = 0.0;
        double fieldJ = 0.0;
        for (int m = 0; m < 3; ++m) {
            fieldI -= qiRotationMatrix1[m][perm[k]] * Vijd[m];
            fieldJ -= qiRotationMatrix1[m][perm[k]] * Vjid[m];
        }
        result.field_i[k] = fieldI;
        result.field_j[k] = fieldJ;
    }
    return result;
}
