#include "ReferenceModAmoebaKernel.h"

#include <array>
#include <cmath>

namespace {

constexpr double sqrtThree = 1.7320508075688772;
constexpr double sqrtFourThirds = 1.1547005383792515;
constexpr double sqrtOneThird = 0.5773502691896258;

auto Dot(const OpenMM::Vec3 &a, const OpenMM::Vec3 &b) -> double {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

auto Cross(const OpenMM::Vec3 &a, const OpenMM::Vec3 &b) -> OpenMM::Vec3 {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

auto Normalize(OpenMM::Vec3 &value) -> void {
    value /= std::sqrt(Dot(value, value));
}

struct MultipoleParticleData {
    OpenMM::Vec3 position;
    double charge;
    std::array<double, 3> sphericalDipole;
    std::array<double, 5> sphericalQuadrupole;
    double dampingFactor;
    double thole;
};

template <typename T>
auto MakeParticleData(const T &particle) -> MultipoleParticleData {
    MultipoleParticleData data;
    data.position = particle.position;
    data.charge = particle.charge;
    data.dampingFactor = particle.damping_factor;
    data.thole = particle.thole;
    data.sphericalDipole = {particle.dipole[2], particle.dipole[0],
                            particle.dipole[1]};
    const auto &q = particle.quadrupole;
    data.sphericalQuadrupole = {
        3.0 * q[8], 3.0 * sqrtFourThirds * q[2], 3.0 * sqrtFourThirds * q[5],
        3.0 * sqrtOneThird * (q[0] - q[4]), 3.0 * sqrtFourThirds * q[1]};
    return data;
}

auto formQIRotationMatrix(const OpenMM::Vec3 &iPosition,
                          const OpenMM::Vec3 &jPosition,
                          const OpenMM::Vec3 &deltaR, double r,
                          double (&rotationMatrix)[3][3]) -> void {
    OpenMM::Vec3 vectorZ = {deltaR[0] / r, deltaR[1] / r, deltaR[2] / r};
    auto vectorX = vectorZ;
    if (iPosition[1] != jPosition[1] || iPosition[2] != jPosition[2]) {
        vectorX[0] += 1.0;
    } else {
        vectorX[1] += 1.0;
    }
    const double dot = vectorZ[0] * vectorX[0] + vectorZ[1] * vectorX[1] +
                       vectorZ[2] * vectorX[2];
    vectorX -= vectorZ * dot;
    Normalize(vectorX);
    const auto vectorY = Cross(vectorZ, vectorX);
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

} // namespace

auto Modify::ReferenceModAmoebaKernel::computeMultipolePair(
    const LabMultipole &inputI, const LabMultipole &inputJ,
    const OpenMM::Vec3 &inducedI, const OpenMM::Vec3 &inducedJ,
    double coupling) const -> MultipolePairResult {
    const bool include_mutual = true;
    const auto particleI = MakeParticleData(inputI);
    const auto particleK = MakeParticleData(inputJ);
    const OpenMM::Vec3 inducedDipoleI = inducedI;
    const OpenMM::Vec3 inducedDipoleJ = inducedJ;
    const OpenMM::Vec3 inducedDipolePolarI = inducedDipoleI;
    const OpenMM::Vec3 inducedDipolePolarJ = inducedDipoleJ;

    OpenMM::Vec3 deltaR = particleK.position - particleI.position;
    double r2 = Dot(deltaR, deltaR);
    double r = std::sqrt(r2);

    double qiRotationMatrix1[3][3];
    formQIRotationMatrix(particleI.position, particleK.position, deltaR, r,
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

    double qiUindI[3], qiUindJ[3], qiUinpI[3], qiUinpJ[3];
    for (int ii = 0; ii < 3; ii++) {
        double valIP = 0.0;
        double valID = 0.0;
        double valJP = 0.0;
        double valJD = 0.0;
        for (int jj = 0; jj < 3; jj++) {
            valIP +=
                inducedDipoleRotationMatrix[ii][jj] * inducedDipolePolarI[jj];
            valID += inducedDipoleRotationMatrix[ii][jj] * inducedDipoleI[jj];
            valJP +=
                inducedDipoleRotationMatrix[ii][jj] * inducedDipolePolarJ[jj];
            valJD += inducedDipoleRotationMatrix[ii][jj] * inducedDipoleJ[jj];
        }
        qiUindI[ii] = valID;
        qiUinpI[ii] = valIP;
        qiUindJ[ii] = valJD;
        qiUinpJ[ii] = valJP;
    }

    double qiQI[9], qiQJ[9];
    qiQI[0] = particleI.charge;
    qiQJ[0] = particleK.charge;
    for (int ii = 0; ii < 3; ii++) {
        double valI = 0.0;
        double valJ = 0.0;
        for (int jj = 0; jj < 3; jj++) {
            valI += qiRotationMatrix1[ii][jj] * particleI.sphericalDipole[jj];
            valJ += qiRotationMatrix1[ii][jj] * particleK.sphericalDipole[jj];
        }
        qiQI[ii + 1] = valI;
        qiQJ[ii + 1] = valJ;
    }
    for (int ii = 0; ii < 5; ii++) {
        double valI = 0.0;
        double valJ = 0.0;
        for (int jj = 0; jj < 5; jj++) {
            valI +=
                qiRotationMatrix2[ii][jj] * particleI.sphericalQuadrupole[jj];
            valJ +=
                qiRotationMatrix2[ii][jj] * particleK.sphericalQuadrupole[jj];
        }
        qiQI[ii + 4] = valI;
        qiQJ[ii + 4] = valJ;
    }

    double qiQIX[9] = {0.0,
                       qiQI[3],
                       0.0,
                       -qiQI[1],
                       sqrtThree * qiQI[6],
                       qiQI[8],
                       -sqrtThree * qiQI[4] - qiQI[7],
                       qiQI[6],
                       -qiQI[5]};
    double qiQIY[9] = {0.0,
                       -qiQI[2],
                       qiQI[1],
                       0.0,
                       -sqrtThree * qiQI[5],
                       sqrtThree * qiQI[4] - qiQI[7],
                       -qiQI[8],
                       qiQI[5],
                       qiQI[6]};
    double qiQIZ[9] = {0.0,      0.0,     -qiQI[3],       qiQI[2],      0.0,
                       -qiQI[6], qiQI[5], -2.0 * qiQI[8], 2.0 * qiQI[7]};
    double qiQJX[9] = {0.0,
                       qiQJ[3],
                       0.0,
                       -qiQJ[1],
                       sqrtThree * qiQJ[6],
                       qiQJ[8],
                       -sqrtThree * qiQJ[4] - qiQJ[7],
                       qiQJ[6],
                       -qiQJ[5]};
    double qiQJY[9] = {0.0,
                       -qiQJ[2],
                       qiQJ[1],
                       0.0,
                       -sqrtThree * qiQJ[5],
                       sqrtThree * qiQJ[4] - qiQJ[7],
                       -qiQJ[8],
                       qiQJ[5],
                       qiQJ[6]};
    double qiQJZ[9] = {0.0,      0.0,     -qiQJ[3],       qiQJ[2],      0.0,
                       -qiQJ[6], qiQJ[5], -2.0 * qiQJ[8], 2.0 * qiQJ[7]};

    double Vij[9], Vji[9], VjiR[9], VijR[9];
    double Vijp[3], Vijd[3], Vjip[3], Vjid[3];
    double rInvVec[7];
    double prefac = coupling;
    double rInv = 1.0 / r;
    rInvVec[1] = prefac * rInv;
    for (int i = 2; i < 7; ++i) { rInvVec[i] = rInvVec[i - 1] * rInv; }

    double mScale = 1.0;
    double dScale = 1.0;
    double pScale = 1.0;
    double uScale = 1.0;
    double dmp = particleI.dampingFactor * particleK.dampingFactor;
    double a =
        particleI.thole < particleK.thole ? particleI.thole : particleK.thole;
    double u = r / dmp;
    double au3 = std::fabs(dmp) > 1.0e-5f ? a * u * u * u : 0.0;
    double expau3 = std::fabs(dmp) > 1.0e-5f ? std::exp(-au3) : 0.0;
    double a2u6 = au3 * au3;
    double a3u9 = a2u6 * au3;
    double thole_c = 1.0 - expau3;
    double thole_d0 = 1.0 - expau3 * (1.0 + 1.5 * au3);
    double thole_d1 = 1.0 - expau3;
    double thole_q0 = 1.0 - expau3 * (1.0 + au3 + a2u6);
    double thole_q1 = 1.0 - expau3 * (1.0 + au3);
    double dthole_c = 1.0 - expau3 * (1.0 + 1.5 * au3);
    double dthole_d0 = 1.0 - expau3 * (1.0 + au3 + 1.5 * a2u6);
    double dthole_d1 = 1.0 - expau3 * (1.0 + au3);
    double dthole_q0 = 1.0 - expau3 * (1.0 + au3 + 0.25 * a2u6 + 0.75 * a3u9);
    double dthole_q1 = 1.0 - expau3 * (1.0 + au3 + 0.75 * a2u6);

    double ePermCoef, dPermCoef, eUIndCoef, dUIndCoef, eUInpCoef, dUInpCoef;
    ePermCoef = rInvVec[1] * mScale;
    dPermCoef = -0.5 * mScale * rInvVec[2];
    Vij[0] = ePermCoef * qiQJ[0];
    Vji[0] = ePermCoef * qiQI[0];
    VijR[0] = dPermCoef * qiQJ[0];
    VjiR[0] = dPermCoef * qiQI[0];

    ePermCoef = rInvVec[2] * mScale;
    eUIndCoef = rInvVec[2] * pScale * thole_c;
    eUInpCoef = rInvVec[2] * dScale * thole_c;
    dPermCoef = -rInvVec[3] * mScale;
    dUIndCoef = -2.0 * rInvVec[3] * pScale * dthole_c;
    dUInpCoef = -2.0 * rInvVec[3] * dScale * dthole_c;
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

    ePermCoef = -2.0 * rInvVec[3] * mScale;
    eUIndCoef = -2.0 * rInvVec[3] * pScale * thole_d0;
    eUInpCoef = -2.0 * rInvVec[3] * dScale * thole_d0;
    dPermCoef = 3.0 * rInvVec[4] * mScale;
    dUIndCoef = 6.0 * rInvVec[4] * pScale * dthole_d0;
    dUInpCoef = 6.0 * rInvVec[4] * dScale * dthole_d0;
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

    ePermCoef = rInvVec[3] * mScale;
    eUIndCoef = rInvVec[3] * pScale * thole_d1;
    eUInpCoef = rInvVec[3] * dScale * thole_d1;
    dPermCoef = -1.5 * rInvVec[4] * mScale;
    dUIndCoef = -3.0 * rInvVec[4] * pScale * dthole_d1;
    dUInpCoef = -3.0 * rInvVec[4] * dScale * dthole_d1;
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

    ePermCoef = rInvVec[4] * 3.0 * mScale;
    eUIndCoef = rInvVec[4] * 3.0 * pScale * thole_q0;
    eUInpCoef = rInvVec[4] * 3.0 * dScale * thole_q0;
    dPermCoef = -6.0 * rInvVec[5] * mScale;
    dUIndCoef = -12.0 * rInvVec[5] * pScale * dthole_q0;
    dUInpCoef = -12.0 * rInvVec[5] * dScale * dthole_q0;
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

    ePermCoef = -sqrtThree * rInvVec[4] * mScale;
    eUIndCoef = -sqrtThree * rInvVec[4] * pScale * thole_q1;
    eUInpCoef = -sqrtThree * rInvVec[4] * dScale * thole_q1;
    dPermCoef = 2.0 * sqrtThree * rInvVec[5] * mScale;
    dUIndCoef = 4.0 * sqrtThree * rInvVec[5] * pScale * dthole_q1;
    dUInpCoef = 4.0 * sqrtThree * rInvVec[5] * dScale * dthole_q1;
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

    ePermCoef = 6.0 * rInvVec[5] * mScale;
    dPermCoef = -15.0 * rInvVec[6] * mScale;
    Vij[4] += ePermCoef * qiQJ[4];
    Vji[4] += ePermCoef * qiQI[4];
    VijR[4] += dPermCoef * qiQJ[4];
    VjiR[4] += dPermCoef * qiQI[4];
    ePermCoef = -4.0 * rInvVec[5] * mScale;
    dPermCoef = 10.0 * rInvVec[6] * mScale;
    Vij[5] += ePermCoef * qiQJ[5];
    Vji[5] += ePermCoef * qiQI[5];
    VijR[5] += dPermCoef * qiQJ[5];
    VjiR[5] += dPermCoef * qiQI[5];
    Vij[6] += ePermCoef * qiQJ[6];
    Vji[6] += ePermCoef * qiQI[6];
    VijR[6] += dPermCoef * qiQJ[6];
    VjiR[6] += dPermCoef * qiQI[6];
    ePermCoef = rInvVec[5] * mScale;
    dPermCoef = -2.5 * rInvVec[6] * mScale;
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

    if (include_mutual) {
        double eCoef = -4.0 * rInvVec[3] * uScale * thole_d0;
        double dCoef = 6.0 * rInvVec[4] * uScale * dthole_d0;
        iEIX += eCoef * (qiUinpI[2] * qiUindJ[0] + qiUindI[2] * qiUinpJ[0]);
        iEJX += eCoef * (qiUinpJ[2] * qiUindI[0] + qiUindJ[2] * qiUinpI[0]);
        iEIY -= eCoef * (qiUinpI[1] * qiUindJ[0] + qiUindI[1] * qiUinpJ[0]);
        iEJY -= eCoef * (qiUinpJ[1] * qiUindI[0] + qiUindJ[1] * qiUinpI[0]);
        fIZ += dCoef * (qiUinpI[0] * qiUindJ[0] + qiUindI[0] * qiUinpJ[0]);
        fJZ += dCoef * (qiUinpJ[0] * qiUindI[0] + qiUindJ[0] * qiUinpI[0]);
        eCoef = 2.0 * rInvVec[3] * uScale * thole_d1;
        dCoef = -3.0 * rInvVec[4] * uScale * dthole_d1;
        iEIX -= eCoef * (qiUinpI[0] * qiUindJ[2] + qiUindI[0] * qiUinpJ[2]);
        iEJX -= eCoef * (qiUinpJ[0] * qiUindI[2] + qiUindJ[0] * qiUinpI[2]);
        iEIY += eCoef * (qiUinpI[0] * qiUindJ[1] + qiUindI[0] * qiUinpJ[1]);
        iEJY += eCoef * (qiUinpJ[0] * qiUindI[1] + qiUindJ[0] * qiUinpI[1]);
        fIZ += dCoef * (qiUinpI[1] * qiUindJ[1] + qiUindI[1] * qiUinpJ[1] +
                        qiUinpI[2] * qiUindJ[2] + qiUindI[2] * qiUinpJ[2]);
        fJZ += dCoef * (qiUinpJ[1] * qiUindI[1] + qiUindJ[1] * qiUinpI[1] +
                        qiUinpJ[2] * qiUindI[2] + qiUindJ[2] * qiUinpI[2]);
    }

    double qiForce[3] = {rInv * (EIY + EJY + iEIY + iEJY),
                         -rInv * (EIX + EJX + iEIX + iEJX), -(fJZ + fIZ)};
    double qiTorqueI[3] = {-EIX, -EIY, -EIZ};
    double qiTorqueJ[3] = {-EJX, -EJY, -EJZ};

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
    return result;
}
