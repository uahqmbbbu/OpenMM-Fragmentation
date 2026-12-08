// ModAmoeba 的 CUDA 设备端源码。
// 公式逐行移植自 Reference 实现，函数与变量名保持一致，便于对照：
//   amoebaRotateToLabFrame     ← RotateToLabFrame
//   modAmoebaMapTorque         ← MapTorqueToForces
//   amoebaComputeMultipolePair ← ComputeMultipolePair
//   amoebaComputeVdw           ← ComputeVdwPair
//   amoebaComputeDipoleFieldPair ← ComputeDipoleFieldPair
//   amoebaComputeInducedDipolePairForce ← ComputeInducedDipolePairForce
//   modAmoebaPermanentField + modAmoebaInduceDirect ← induceDipoles（Direct）
//   modAmoebaDipoleField + modAmoebaScfInit/Step ← solveMutualDipoles（Mutual）
//   modAmoebaPairs + modAmoebaInducedPairs ← computeInteractions
// 编译时需要先拼接 GetCudaModifyCommonSource()（real/mixed/real4 与定点转换），
// 并由主机端定义 AMOEBA_* 宏（坐标轴类型编号、库仑常数、Debye 换算与 SCF 的
// block 大小）。
// 原子对列表有两份：S（片段间非键对）用于永久场、多极静电与 vdW；溶质全部
// 原子对用于 mutual SCF 的偶极场与诱导–诱导力（片段内的偶极耦合同样计入）。
//
// 与 Reference 的差异：奇异坐标系在 Reference 中抛异常，设备端无法抛出，
// 会得到 NaN。

#include "CudaModAmoebaSources.h"

namespace {

auto GetVectorSource() -> std::string {
    return R"CUDA(
// 自定义向量类型，避免与 OpenMM 自带的 real3/float3 运算符重名
struct avec3 {
    real x, y, z;
};
__device__ inline avec3 av(real x, real y, real z) {
    avec3 v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}
__device__ inline avec3 av(const real4 &p) { return av(p.x, p.y, p.z); }
__device__ inline avec3 operator+(avec3 a, avec3 b) { return av(a.x+b.x, a.y+b.y, a.z+b.z); }
__device__ inline avec3 operator-(avec3 a, avec3 b) { return av(a.x-b.x, a.y-b.y, a.z-b.z); }
__device__ inline avec3 operator-(avec3 a) { return av(-a.x, -a.y, -a.z); }
__device__ inline avec3 operator*(avec3 a, real s) { return av(a.x*s, a.y*s, a.z*s); }
__device__ inline avec3 operator*(real s, avec3 a) { return av(a.x*s, a.y*s, a.z*s); }
__device__ inline avec3 operator/(avec3 a, real s) { return av(a.x/s, a.y/s, a.z/s); }
__device__ inline void operator+=(avec3 &a, avec3 b) { a = a + b; }
__device__ inline void operator-=(avec3 &a, avec3 b) { a = a - b; }
__device__ inline void operator/=(avec3 &a, real s) { a = a / s; }
__device__ inline real dot(avec3 a, avec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ inline avec3 cross(avec3 a, avec3 b) {
    return av(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
__device__ inline real comp(avec3 a, int k) { return k == 0 ? a.x : (k == 1 ? a.y : a.z); }

// 原地归一化并返回原长度
__device__ inline real amoebaNormalize(avec3 &value) {
    const real norm = sqrt(dot(value, value));
    value /= norm;
    return norm;
}

// ZOnly 坐标系的 x 参考方向：取与单位 z 轴不接近平行的坐标轴
__device__ inline avec3 amoebaZOnlyReferenceAxis(avec3 unit_z) {
    return fabs(unit_z.x) < (real) 0.866 ? av(1, 0, 0) : av(0, 1, 0);
}

// 两个单位向量夹角的正弦
__device__ inline real amoebaSinBetween(avec3 a, avec3 b) {
    const real c = dot(a, b);
    return sqrt(max((real) 0, 1 - c*c));
}

__device__ inline void amoebaAddForce(unsigned long long *forceBuffers, int atom,
                                      int paddedNumAtoms, avec3 f) {
    atomicAdd(&forceBuffers[atom], modifyRealToFixedPoint(f.x));
    atomicAdd(&forceBuffers[atom+paddedNumAtoms], modifyRealToFixedPoint(f.y));
    atomicAdd(&forceBuffers[atom+2*paddedNumAtoms], modifyRealToFixedPoint(f.z));
}
)CUDA";
}

// 每个溶质原子一个线程：posq 按 atomMap 取出，经 modifyUnwrapPosition 扣除
// 周期像平移，得到与 Reference 一致的非周期坐标
auto GetGatherSource() -> std::string {
    return R"CUDA(
extern "C" __global__ void modAmoebaGatherPositions(
        const real4* __restrict__ posq,
        const int* __restrict__ atomMap,
        const int* __restrict__ cellOffsets,
        real4* __restrict__ positions,
        int numAtoms, double4 boxA, double4 boxB, double4 boxC) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numAtoms)
        return;
    const real4 p = posq[atomMap[i]];
    const double3 unwrapped =
        modifyUnwrapPosition(p.x, p.y, p.z, cellOffsets, i, boxA, boxB, boxC);
    real4 result;
    result.x = (real) unwrapped.x;
    result.y = (real) unwrapped.y;
    result.z = (real) unwrapped.z;
    result.w = 0;
    positions[i] = result;
}
)CUDA";
}

auto GetLocalFrameSource() -> std::string {
    return R"CUDA(
// multipole 布局：[charge, dipole(3), quadrupole(9)]
#define AMOEBA_MULTIPOLE_SIZE 13

__device__ void amoebaRotateToLabFrame(
        const int4 axes, int particle, const real4* __restrict__ positions,
        const real* __restrict__ local, real* __restrict__ result) {
    const int axis_type = axes.x;
    const int atom_z = axes.y;
    const int atom_x = axes.z;
    const int atom_y = axes.w;
    for (int k = 0; k < AMOEBA_MULTIPOLE_SIZE; ++k)
        result[k] = local[k];
    real *dipole = result + 1;
    real *quadrupole = result + 4;

    if (axis_type == AMOEBA_Z_THEN_X && atom_y >= 0) {
        const avec3 delta_ad = av(positions[particle]) - av(positions[atom_y]);
        const avec3 delta_bd = av(positions[atom_z]) - av(positions[atom_y]);
        const avec3 delta_cd = av(positions[atom_x]) - av(positions[atom_y]);
        if (dot(cross(delta_bd, delta_cd), delta_ad) < 0) {
            dipole[1] *= -1;
            quadrupole[1] *= -1;
            quadrupole[3] *= -1;
            quadrupole[5] *= -1;
            quadrupole[7] *= -1;
        }
    }

    if (atom_z < 0 || axis_type == AMOEBA_NO_AXIS_TYPE)
        return;

    const avec3 center = av(positions[particle]);
    avec3 vector_z = av(positions[atom_z]) - center;
    amoebaNormalize(vector_z);
    avec3 vector_x;
    avec3 vector_y;
    if (axis_type == AMOEBA_Z_ONLY) {
        vector_x = amoebaZOnlyReferenceAxis(vector_z);
    } else {
        vector_x = av(positions[atom_x]) - center;
        if (axis_type == AMOEBA_BISECTOR) {
            amoebaNormalize(vector_x);
            vector_z += vector_x;
            amoebaNormalize(vector_z);
        } else if (axis_type == AMOEBA_Z_BISECT ||
                   axis_type == AMOEBA_THREE_FOLD) {
            amoebaNormalize(vector_x);
            vector_y = av(positions[atom_y]) - center;
            amoebaNormalize(vector_y);
            if (axis_type == AMOEBA_Z_BISECT) {
                vector_x += vector_y;
                amoebaNormalize(vector_x);
            } else {
                vector_z += vector_x + vector_y;
                amoebaNormalize(vector_z);
            }
        }
    }

    vector_x -= vector_z * dot(vector_z, vector_x);
    amoebaNormalize(vector_x);
    vector_y = cross(vector_z, vector_x);
    const avec3 rotation[3] = {vector_x, vector_y, vector_z};

    // 手性翻转后的偶极、四极矩作为旋转输入
    const real local_dipole[3] = {dipole[0], dipole[1], dipole[2]};
    for (int a = 0; a < 3; ++a) {
        dipole[a] = 0;
        for (int b = 0; b < 3; ++b)
            dipole[a] += comp(rotation[b], a) * local_dipole[b];
    }

    real local_quadrupole[9];
    for (int k = 0; k < 9; ++k)
        local_quadrupole[k] = quadrupole[k];
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            real value = 0;
            for (int c = 0; c < 3; ++c)
                for (int d = 0; d < 3; ++d)
                    value += comp(rotation[c], a) * comp(rotation[d], b) *
                             local_quadrupole[3*c+d];
            quadrupole[3*a+b] = value;
        }
    }
}

// 每个溶质原子一个线程：局部→实验室坐标系、vdW 缩减位点、清零扭矩
extern "C" __global__ void modAmoebaUpdateSites(
        const real4* __restrict__ positions,
        const int4* __restrict__ siteAxes,
        const real* __restrict__ localMultipoles,
        const int* __restrict__ vdwParent,
        const real* __restrict__ vdwReduction,
        real* __restrict__ labMultipoles,
        real4* __restrict__ vdwPositions,
        unsigned long long* __restrict__ torqueBuffers,
        unsigned long long* __restrict__ fieldBuffers,
        int numAtoms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numAtoms)
        return;
    amoebaRotateToLabFrame(siteAxes[i], i, positions,
                           localMultipoles + AMOEBA_MULTIPOLE_SIZE*i,
                           labMultipoles + AMOEBA_MULTIPOLE_SIZE*i);

    const real reduction = vdwReduction[i];
    if (reduction == 0) {
        vdwPositions[i] = positions[i];
    } else {
        const avec3 parent = av(positions[vdwParent[i]]);
        const avec3 site = parent + reduction * (av(positions[i]) - parent);
        real4 result;
        result.x = site.x;
        result.y = site.y;
        result.z = site.z;
        result.w = 0;
        vdwPositions[i] = result;
    }

    torqueBuffers[i] = 0;
    torqueBuffers[i+numAtoms] = 0;
    torqueBuffers[i+2*numAtoms] = 0;
    fieldBuffers[i] = 0;
    fieldBuffers[i+numAtoms] = 0;
    fieldBuffers[i+2*numAtoms] = 0;
}

// 每个溶质原子一个线程：把扭矩转换为轴原子与中心原子上的力，写入 full 力缓冲
extern "C" __global__ void modAmoebaMapTorque(
        const real4* __restrict__ positions,
        const int4* __restrict__ siteAxes,
        const unsigned long long* __restrict__ torqueBuffers,
        const int* __restrict__ atomMap,
        unsigned long long* __restrict__ forceBuffers,
        int numAtoms, int paddedNumAtoms) {
    const int particle = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle >= numAtoms)
        return;
    const int4 axes = siteAxes[particle];
    const int axis_type = axes.x;
    const int atom_z = axes.y;
    const int atom_x = axes.z;
    const int atom_y = axes.w;
    if (axis_type == AMOEBA_NO_AXIS_TYPE)
        return;

    const real scale = (real) (1.0/4294967296.0);
    const avec3 torque = av(
        scale * (real) ((long long) torqueBuffers[particle]),
        scale * (real) ((long long) torqueBuffers[particle+numAtoms]),
        scale * (real) ((long long) torqueBuffers[particle+2*numAtoms]));

    const avec3 center = av(positions[particle]);
    avec3 vector_u = av(positions[atom_z]) - center;
    // ZOnly 可能没有 x 轴原子，改用与 RotateToLabFrame 相同的参考方向
    avec3 vector_v = atom_x < 0
            ? amoebaZOnlyReferenceAxis(vector_u / sqrt(dot(vector_u, vector_u)))
            : av(positions[atom_x]) - center;
    avec3 vector_w;
    if (atom_y >= 0 &&
        (axis_type == AMOEBA_Z_BISECT || axis_type == AMOEBA_THREE_FOLD)) {
        vector_w = av(positions[atom_y]) - center;
    } else {
        vector_w = cross(vector_u, vector_v);
    }

    const real norm_u = amoebaNormalize(vector_u);
    const real norm_v = amoebaNormalize(vector_v);
    const real norm_w = amoebaNormalize(vector_w);
    avec3 vector_uv = cross(vector_v, vector_u);
    avec3 vector_uw = cross(vector_w, vector_u);
    avec3 vector_vw = cross(vector_w, vector_v);
    amoebaNormalize(vector_uv);
    amoebaNormalize(vector_uw);
    amoebaNormalize(vector_vw);

    const real dphi_u = -dot(vector_u, torque);
    const real dphi_v = -dot(vector_v, torque);
    const real dphi_w = -dot(vector_w, torque);
    const real sin_uv = amoebaSinBetween(vector_u, vector_v);

    const int full_particle = atomMap[particle];
    const int full_z = atomMap[atom_z];

    if (axis_type == AMOEBA_Z_THEN_X || axis_type == AMOEBA_BISECTOR) {
        const real factor1 = dphi_v / (norm_u * sin_uv);
        real factor2 = dphi_w / norm_u;
        const real factor3 = -dphi_u / (norm_v * sin_uv);
        real factor4 = 0;
        if (axis_type == AMOEBA_BISECTOR) {
            factor2 *= (real) 0.5;
            factor4 = (real) 0.5 * dphi_w / norm_v;
        }
        const avec3 force_u = vector_uv * factor1 + vector_uw * factor2;
        const avec3 force_v = vector_uv * factor3 + vector_vw * factor4;
        amoebaAddForce(forceBuffers, full_z, paddedNumAtoms, -force_u);
        amoebaAddForce(forceBuffers, atomMap[atom_x], paddedNumAtoms, -force_v);
        amoebaAddForce(forceBuffers, full_particle, paddedNumAtoms, force_u + force_v);
        return;
    }

    if (axis_type == AMOEBA_Z_ONLY) {
        const avec3 force_u = vector_uv * (dphi_v / (norm_u * sin_uv)) +
                              vector_uw * (dphi_w / norm_u);
        amoebaAddForce(forceBuffers, full_z, paddedNumAtoms, -force_u);
        amoebaAddForce(forceBuffers, full_particle, paddedNumAtoms, force_u);
        return;
    }

    if (axis_type == AMOEBA_Z_BISECT) {
        avec3 vector_r = vector_v + vector_w;
        avec3 vector_s = cross(vector_u, vector_r);
        amoebaNormalize(vector_r);
        amoebaNormalize(vector_s);
        avec3 vector_ur = cross(vector_r, vector_u);
        avec3 vector_us = cross(vector_s, vector_u);
        avec3 vector_vs = cross(vector_s, vector_v);
        avec3 vector_ws = cross(vector_s, vector_w);
        amoebaNormalize(vector_ur);
        amoebaNormalize(vector_us);
        amoebaNormalize(vector_vs);
        amoebaNormalize(vector_ws);

        const real sin_ur = amoebaSinBetween(vector_u, vector_r);
        avec3 t1 = vector_v - vector_s * dot(vector_v, vector_s);
        avec3 t2 = vector_w - vector_s * dot(vector_w, vector_s);
        amoebaNormalize(t1);
        amoebaNormalize(t2);
        const real sin_ut =
            amoebaSinBetween(vector_u, t1) + amoebaSinBetween(vector_u, t2);
        const real dphi_r = -dot(vector_r, torque);
        const real dphi_s = -dot(vector_s, torque);

        const avec3 force_u = vector_ur * (dphi_r / (norm_u * sin_ur)) +
                              vector_us * (dphi_s / norm_u);
        const avec3 force_v = (vector_s * amoebaSinBetween(vector_v, vector_s) -
                               t1 * dot(vector_v, vector_s)) *
                              (dphi_u / (norm_v * sin_ut));
        const avec3 force_w = (vector_s * amoebaSinBetween(vector_w, vector_s) -
                               t2 * dot(vector_w, vector_s)) *
                              (dphi_u / (norm_w * sin_ut));
        amoebaAddForce(forceBuffers, full_z, paddedNumAtoms, -force_u);
        amoebaAddForce(forceBuffers, atomMap[atom_x], paddedNumAtoms, -force_v);
        amoebaAddForce(forceBuffers, atomMap[atom_y], paddedNumAtoms, -force_w);
        amoebaAddForce(forceBuffers, full_particle, paddedNumAtoms,
                       force_u + force_v + force_w);
        return;
    }

    if (axis_type == AMOEBA_THREE_FOLD) {
        const real sin_uw = amoebaSinBetween(vector_u, vector_w);
        const real sin_vw = amoebaSinBetween(vector_v, vector_w);
        avec3 force_u = vector_uw * (dphi_w / (norm_u * sin_uw)) +
                        vector_uv * (dphi_v / (norm_u * sin_uv)) -
                        vector_uw * (dphi_u / (norm_u * sin_uw)) -
                        vector_uv * (dphi_u / (norm_u * sin_uv));
        avec3 force_v = vector_vw * (dphi_w / (norm_v * sin_vw)) -
                        vector_uv * (dphi_u / (norm_v * sin_uv)) -
                        vector_vw * (dphi_v / (norm_v * sin_vw)) +
                        vector_uv * (dphi_v / (norm_v * sin_uv));
        avec3 force_w = -vector_uw * (dphi_u / (norm_w * sin_uw)) -
                        vector_vw * (dphi_v / (norm_w * sin_vw)) +
                        vector_uw * (dphi_w / (norm_w * sin_uw)) +
                        vector_vw * (dphi_w / (norm_w * sin_vw));
        force_u /= 3;
        force_v /= 3;
        force_w /= 3;
        amoebaAddForce(forceBuffers, full_z, paddedNumAtoms, -force_u);
        amoebaAddForce(forceBuffers, atomMap[atom_x], paddedNumAtoms, -force_v);
        amoebaAddForce(forceBuffers, atomMap[atom_y], paddedNumAtoms, -force_w);
        amoebaAddForce(forceBuffers, full_particle, paddedNumAtoms,
                       force_u + force_v + force_w);
    }
}
)CUDA";
}

auto GetVdwSource() -> std::string {
    return R"CUDA(
// 单对 vdW，移植自 AmoebaReferenceVdwForce::calculatePairIxn；
// r_ij = r_i - r_j（缩减位点坐标），返回作用在 i 上的力。
// 不截断；势函数由 AmoebaVdwForce 决定，见 ModAmoebaSetup.h：
//   AMOEBA_VDW_LENNARD_JONES：4ε((σ/r)^12 - (σ/r)^6)，否则 buffered 14-7
__device__ real amoebaComputeVdw(avec3 r_ij, real epsilon, real sigma,
                                 avec3 &force_i) {
    const real r = sqrt(dot(r_ij, r_ij));

#ifdef AMOEBA_VDW_LENNARD_JONES
    const real pp1 = sigma / r;
    const real pp2 = pp1 * pp1;
    const real pp6 = pp2 * pp2 * pp2;
    const real pp12 = pp6 * pp6;
    real energy = 4 * epsilon * (pp12 - pp6);
    real dEdR = -24 * epsilon * (2 * pp12 - pp6) / r;
#else
    const real one_plus_delta_7 = (real) (1.07*1.07*1.07*1.07*1.07*1.07*1.07);
    const real rho = r / sigma;
    const real rho2 = rho * rho;
    const real rho6 = rho2 * rho2 * rho2;
    const real rho7 = rho6 * rho;
    const real rho_plus = rho + (real) 0.07;
    const real rho_plus2 = rho_plus * rho_plus;
    const real rho_plus6 = rho_plus2 * rho_plus2 * rho_plus2;

    const real t1 = one_plus_delta_7 / (rho_plus6 * rho_plus);
    const real t2 = (real) 1.12 / (rho7 + (real) 0.12);
    const real dt1 = -7 * t1 / rho_plus;
    const real dt2 = -7 * t2 * rho6 / (rho7 + (real) 0.12);
    real energy = epsilon * t1 * (t2 - 2);
    real dEdR = epsilon * (dt1 * (t2 - 2) + t1 * dt2) / sigma;
#endif
    force_i = r_ij * (-dEdR / r);
    return energy;
}

// vdW 力作用在缩减位点上，按杠杆关系分给原子本身和 parent
__device__ inline void amoebaAddVdwForce(
        unsigned long long *forceBuffers, const int *atomMap,
        const int *vdwParent, const real *vdwReduction, int particle,
        int paddedNumAtoms, avec3 force) {
    const int parent = vdwParent[particle];
    if (parent == particle) {
        amoebaAddForce(forceBuffers, atomMap[particle], paddedNumAtoms, force);
    } else {
        const real reduction = vdwReduction[particle];
        amoebaAddForce(forceBuffers, atomMap[particle], paddedNumAtoms,
                       reduction * force);
        amoebaAddForce(forceBuffers, atomMap[parent], paddedNumAtoms,
                       (1 - reduction) * force);
    }
}
)CUDA";
}

// 移植自 ReferenceModAmoebaElectrostatic.cpp；变量名与上游
// AmoebaReferenceMultipoleForce::calculateElectrostaticPairIxn 一致
auto GetElectrostaticSource() -> std::string {
    return R"CUDA(
#define AMOEBA_SQRT_THREE ((real) 1.7320508075688772)
#define AMOEBA_SQRT_FOUR_THIRDS ((real) 1.1547005383792515)
#define AMOEBA_SQRT_ONE_THIRD ((real) 0.5773502691896258)

// 偶极与四极矩的实球谐表示，分量顺序为 (z, x, y)
__device__ inline void amoebaToSpherical(const real *lab, real &charge,
                                         real (&dipole)[3], real (&quadrupole)[5]) {
    charge = lab[0];
    const real *d = lab + 1;
    dipole[0] = d[2];
    dipole[1] = d[0];
    dipole[2] = d[1];
    const real *q = lab + 4;
    quadrupole[0] = 3 * q[8];
    quadrupole[1] = 3 * AMOEBA_SQRT_FOUR_THIRDS * q[2];
    quadrupole[2] = 3 * AMOEBA_SQRT_FOUR_THIRDS * q[5];
    quadrupole[3] = 3 * AMOEBA_SQRT_ONE_THIRD * (q[0] - q[4]);
    quadrupole[4] = 3 * AMOEBA_SQRT_FOUR_THIRDS * q[1];
}

// 以 i→j 为 z 轴的 quasi-internal 坐标系旋转矩阵（球谐分量顺序）
__device__ inline void amoebaFormQIRotationMatrix(
        avec3 iPosition, avec3 jPosition, avec3 deltaR, real r,
        real (&rotationMatrix)[3][3]) {
    const avec3 vectorZ = deltaR / r;
    avec3 vectorX = vectorZ;
    if (iPosition.y != jPosition.y || iPosition.z != jPosition.z)
        vectorX.x += 1;
    else
        vectorX.y += 1;
    vectorX -= vectorZ * dot(vectorZ, vectorX);
    vectorX /= sqrt(dot(vectorX, vectorX));
    const avec3 vectorY = cross(vectorZ, vectorX);
    rotationMatrix[0][0] = vectorZ.z;
    rotationMatrix[0][1] = vectorZ.x;
    rotationMatrix[0][2] = vectorZ.y;
    rotationMatrix[1][0] = vectorX.z;
    rotationMatrix[1][1] = vectorX.x;
    rotationMatrix[1][2] = vectorX.y;
    rotationMatrix[2][0] = vectorY.z;
    rotationMatrix[2][1] = vectorY.x;
    rotationMatrix[2][2] = vectorY.y;
}

// 由偶极旋转矩阵 D1 构造四极矩（l = 2）的旋转矩阵 D2
__device__ inline void amoebaBuildSphericalQuadrupoleRotationMatrix(
        const real (&D1)[3][3], real (&D2)[5][5]) {
    const real sqrtThree = AMOEBA_SQRT_THREE;
    D2[0][0] = (real) 0.5 * (3 * D1[0][0] * D1[0][0] - 1);
    D2[1][0] = sqrtThree * D1[0][0] * D1[1][0];
    D2[2][0] = sqrtThree * D1[0][0] * D1[2][0];
    D2[3][0] = (real) 0.5 * sqrtThree * (D1[1][0] * D1[1][0] - D1[2][0] * D1[2][0]);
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
    D2[0][3] = (real) 0.5 * sqrtThree * (D1[0][1] * D1[0][1] - D1[0][2] * D1[0][2]);
    D2[1][3] = D1[0][1] * D1[1][1] - D1[0][2] * D1[1][2];
    D2[2][3] = D1[0][1] * D1[2][1] - D1[0][2] * D1[2][2];
    D2[3][3] = (real) 0.5 * (D1[1][1] * D1[1][1] - D1[2][1] * D1[2][1] -
                             D1[1][2] * D1[1][2] + D1[2][2] * D1[2][2]);
    D2[4][3] = D1[1][1] * D1[2][1] - D1[1][2] * D1[2][2];
    D2[0][4] = sqrtThree * D1[0][1] * D1[0][2];
    D2[1][4] = D1[1][1] * D1[0][2] + D1[0][1] * D1[1][2];
    D2[2][4] = D1[2][1] * D1[0][2] + D1[0][1] * D1[2][2];
    D2[3][4] = D1[1][1] * D1[1][2] - D1[2][1] * D1[2][2];
    D2[4][4] = D1[2][1] * D1[1][2] + D1[1][1] * D1[2][2];
}

// Thole 阻尼的 a u^3 与 exp(-a u^3)，u = r / (damping_i damping_j)，
// a = min(thole_i, thole_j)；amoebaComputeMultipolePair、
// amoebaComputeDipoleFieldPair 与 amoebaComputeInducedDipolePairForce 共用，
// 保证 SCF 的诱导场与力的阻尼一致
__device__ inline void amoebaTholeExponent(real r, real tholeI, real tholeJ,
                                           real dampingI, real dampingJ,
                                           real &au3, real &expau3) {
    const real dmp = dampingI * dampingJ;
    const real a = tholeI < tholeJ ? tholeI : tholeJ;
    const real u = r / dmp;
    au3 = fabs(dmp) > 1.0e-5f ? a * u * u * u : (real) 0;
    expau3 = fabs(dmp) > 1.0e-5f ? exp(-au3) : (real) 0;
}

// 单对偶极场（← ComputeDipoleFieldPair）：dipoleJ 在 i 处、dipoleI 在 j 处的
// Thole 阻尼场 kc / r^3 [2 d0 (d·n) n - d1 (d - (d·n) n)]，d0/d1 与 OpenMM
// 原生诱导场的 thole_d0/thole_d1 相同
__device__ inline void amoebaComputeDipoleFieldPair(
        avec3 positionI, avec3 positionJ, avec3 dipoleI, avec3 dipoleJ,
        real tholeI, real tholeJ, real dampingI, real dampingJ,
        avec3 &field_i, avec3 &field_j) {
    const avec3 deltaR = positionJ - positionI;
    const real r = sqrt(dot(deltaR, deltaR));
    const avec3 n = deltaR / r;
    real au3, expau3;
    amoebaTholeExponent(r, tholeI, tholeJ, dampingI, dampingJ, au3, expau3);
    const real thole_d0 = 1 - expau3 * (1 + (real) 1.5 * au3);
    const real thole_d1 = 1 - expau3;
    const real scale = (real) AMOEBA_INV_4PI_EPSILON0 / (r * r * r);
    const real parallel = scale * (2 * thole_d0 + thole_d1);
    const real perpendicular = scale * thole_d1;
    field_i = n * (parallel * dot(dipoleJ, n)) - dipoleJ * perpendicular;
    field_j = n * (parallel * dot(dipoleI, n)) - dipoleI * perpendicular;
}

// 单对诱导偶极之间的作用 E_dd = -nu_i·T_ij·nu_j 在固定 nu 下的负梯度
// （← ComputeInducedDipolePairForce，公式见该函数注释），返回作用在 i 上的力，
// 作用在 j 上的为其相反数。只给出力：能量已含在 -nu·G / 2 - nu·r / 2 中
__device__ inline avec3 amoebaComputeInducedDipolePairForce(
        avec3 positionI, avec3 positionJ, avec3 a, avec3 b,
        real tholeI, real tholeJ, real dampingI, real dampingJ) {
    const avec3 deltaR = positionJ - positionI;
    const real r = sqrt(dot(deltaR, deltaR));
    real au3, expau3;
    amoebaTholeExponent(r, tholeI, tholeJ, dampingI, dampingJ, au3, expau3);
    const real lambda5 = 1 - expau3 * (1 + au3);
    const real rInv = 1 / r;
    const real rInv2 = rInv * rInv;
    const real kc3 = (real) AMOEBA_INV_4PI_EPSILON0 * rInv * rInv2;
    const real f = 3 * kc3 * lambda5 * rInv2;
    const real df = -3 * kc3 * rInv2 * rInv * (5 * lambda5 - 3 * expau3 * au3 * au3);
    const real dg = -3 * kc3 * rInv * lambda5;
    const real aR = dot(a, deltaR);
    const real bR = dot(b, deltaR);
    return deltaR * (rInv * (dg * dot(a, b) - df * aR * bR)) - (a * bR + b * aR) * f;
}

// 单对 permanent multipole + 诱导偶极静电作用（非周期、无截断），只含
// 永久–永久与永久–诱导作用，诱导偶极之间的力见 amoebaComputeInducedDipolePairForce。
// labI/labJ 为实验室坐标系多极矩，uindI/uindJ 为诱导偶极；
// 返回能量，force_i/torque_i/torque_j 为输出（force_j = -force_i），
// field_i/field_j 为对方永久多极在本粒子处的场（与诱导偶极无关）
__device__ real amoebaComputeMultipolePair(
        avec3 positionI, avec3 positionJ,
        const real *labI, const real *labJ,
        const real *uindI, const real *uindJ,
        real tholeI, real tholeJ, real dampingI, real dampingJ, real mScale,
        avec3 &force_i, avec3 &torque_i, avec3 &torque_j,
        avec3 &field_i, avec3 &field_j) {
    const real sqrtThree = AMOEBA_SQRT_THREE;

    real chargeI, chargeJ;
    real dipoleI[3], dipoleJ[3];
    real quadrupoleI[5], quadrupoleJ[5];
    amoebaToSpherical(labI, chargeI, dipoleI, quadrupoleI);
    amoebaToSpherical(labJ, chargeJ, dipoleJ, quadrupoleJ);

    const avec3 deltaR = positionJ - positionI;
    const real r = sqrt(dot(deltaR, deltaR));

    real qiRotationMatrix1[3][3];
    amoebaFormQIRotationMatrix(positionI, positionJ, deltaR, r, qiRotationMatrix1);
    real qiRotationMatrix2[5][5];
    amoebaBuildSphericalQuadrupoleRotationMatrix(qiRotationMatrix1, qiRotationMatrix2);
    real forceRotationMatrix[3][3];
    forceRotationMatrix[0][0] = qiRotationMatrix1[1][1];
    forceRotationMatrix[0][1] = qiRotationMatrix1[2][1];
    forceRotationMatrix[0][2] = qiRotationMatrix1[0][1];
    forceRotationMatrix[1][0] = qiRotationMatrix1[1][2];
    forceRotationMatrix[1][1] = qiRotationMatrix1[2][2];
    forceRotationMatrix[1][2] = qiRotationMatrix1[0][2];
    forceRotationMatrix[2][0] = qiRotationMatrix1[1][0];
    forceRotationMatrix[2][1] = qiRotationMatrix1[2][0];
    forceRotationMatrix[2][2] = qiRotationMatrix1[0][0];
    real inducedDipoleRotationMatrix[3][3];
    inducedDipoleRotationMatrix[0][0] = (real) 0.5 * qiRotationMatrix1[0][1];
    inducedDipoleRotationMatrix[0][1] = (real) 0.5 * qiRotationMatrix1[0][2];
    inducedDipoleRotationMatrix[0][2] = (real) 0.5 * qiRotationMatrix1[0][0];
    inducedDipoleRotationMatrix[1][0] = (real) 0.5 * qiRotationMatrix1[1][1];
    inducedDipoleRotationMatrix[1][1] = (real) 0.5 * qiRotationMatrix1[1][2];
    inducedDipoleRotationMatrix[1][2] = (real) 0.5 * qiRotationMatrix1[1][0];
    inducedDipoleRotationMatrix[2][0] = (real) 0.5 * qiRotationMatrix1[2][1];
    inducedDipoleRotationMatrix[2][1] = (real) 0.5 * qiRotationMatrix1[2][2];
    inducedDipoleRotationMatrix[2][2] = (real) 0.5 * qiRotationMatrix1[2][0];

    real qiUindI[3], qiUindJ[3];
    for (int ii = 0; ii < 3; ii++) {
        real valI = 0;
        real valJ = 0;
        for (int jj = 0; jj < 3; jj++) {
            valI += inducedDipoleRotationMatrix[ii][jj] * uindI[jj];
            valJ += inducedDipoleRotationMatrix[ii][jj] * uindJ[jj];
        }
        qiUindI[ii] = valI;
        qiUindJ[ii] = valJ;
    }
    // direct 与 polar 诱导偶极相同
    const real (&qiUinpI)[3] = qiUindI;
    const real (&qiUinpJ)[3] = qiUindJ;

    real qiQI[9], qiQJ[9];
    qiQI[0] = chargeI;
    qiQJ[0] = chargeJ;
    for (int ii = 0; ii < 3; ii++) {
        real valI = 0;
        real valJ = 0;
        for (int jj = 0; jj < 3; jj++) {
            valI += qiRotationMatrix1[ii][jj] * dipoleI[jj];
            valJ += qiRotationMatrix1[ii][jj] * dipoleJ[jj];
        }
        qiQI[ii + 1] = valI;
        qiQJ[ii + 1] = valJ;
    }
    for (int ii = 0; ii < 5; ii++) {
        real valI = 0;
        real valJ = 0;
        for (int jj = 0; jj < 5; jj++) {
            valI += qiRotationMatrix2[ii][jj] * quadrupoleI[jj];
            valJ += qiRotationMatrix2[ii][jj] * quadrupoleJ[jj];
        }
        qiQI[ii + 4] = valI;
        qiQJ[ii + 4] = valJ;
    }

    const real qiQIX[9] = {0, qiQI[3], 0, -qiQI[1], sqrtThree * qiQI[6],
                           qiQI[8], -sqrtThree * qiQI[4] - qiQI[7], qiQI[6],
                           -qiQI[5]};
    const real qiQIY[9] = {0, -qiQI[2], qiQI[1], 0, -sqrtThree * qiQI[5],
                           sqrtThree * qiQI[4] - qiQI[7], -qiQI[8], qiQI[5],
                           qiQI[6]};
    const real qiQIZ[9] = {0, 0, -qiQI[3], qiQI[2], 0, -qiQI[6], qiQI[5],
                           -2 * qiQI[8], 2 * qiQI[7]};
    const real qiQJX[9] = {0, qiQJ[3], 0, -qiQJ[1], sqrtThree * qiQJ[6],
                           qiQJ[8], -sqrtThree * qiQJ[4] - qiQJ[7], qiQJ[6],
                           -qiQJ[5]};
    const real qiQJY[9] = {0, -qiQJ[2], qiQJ[1], 0, -sqrtThree * qiQJ[5],
                           sqrtThree * qiQJ[4] - qiQJ[7], -qiQJ[8], qiQJ[5],
                           qiQJ[6]};
    const real qiQJZ[9] = {0, 0, -qiQJ[3], qiQJ[2], 0, -qiQJ[6], qiQJ[5],
                           -2 * qiQJ[8], 2 * qiQJ[7]};

    real Vij[9], Vji[9], VjiR[9], VijR[9];
    real Vijp[3], Vijd[3], Vjip[3], Vjid[3];
    real rInvVec[7];
    const real rInv = 1 / r;
    rInvVec[1] = (real) AMOEBA_INV_4PI_EPSILON0 * rInv;
    for (int i = 2; i < 7; ++i)
        rInvVec[i] = rInvVec[i - 1] * rInv;

    real au3, expau3;
    amoebaTholeExponent(r, tholeI, tholeJ, dampingI, dampingJ, au3, expau3);
    const real a2u6 = au3 * au3;
    const real a3u9 = a2u6 * au3;
    const real thole_c = 1 - expau3;
    const real thole_d0 = 1 - expau3 * (1 + (real) 1.5 * au3);
    const real thole_d1 = 1 - expau3;
    const real thole_q0 = 1 - expau3 * (1 + au3 + a2u6);
    const real thole_q1 = 1 - expau3 * (1 + au3);
    const real dthole_c = 1 - expau3 * (1 + (real) 1.5 * au3);
    const real dthole_d0 = 1 - expau3 * (1 + au3 + (real) 1.5 * a2u6);
    const real dthole_d1 = 1 - expau3 * (1 + au3);
    const real dthole_q0 =
        1 - expau3 * (1 + au3 + (real) 0.25 * a2u6 + (real) 0.75 * a3u9);
    const real dthole_q1 = 1 - expau3 * (1 + au3 + (real) 0.75 * a2u6);

    real ePermCoef, dPermCoef, eUIndCoef, dUIndCoef, eUInpCoef, dUInpCoef;
    ePermCoef = mScale * rInvVec[1];
    dPermCoef = -(real) 0.5 * mScale * rInvVec[2];
    Vij[0] = ePermCoef * qiQJ[0];
    Vji[0] = ePermCoef * qiQI[0];
    VijR[0] = dPermCoef * qiQJ[0];
    VjiR[0] = dPermCoef * qiQI[0];

    ePermCoef = mScale * rInvVec[2];
    eUIndCoef = rInvVec[2] * thole_c;
    eUInpCoef = rInvVec[2] * thole_c;
    dPermCoef = -mScale * rInvVec[3];
    dUIndCoef = -2 * rInvVec[3] * dthole_c;
    dUInpCoef = -2 * rInvVec[3] * dthole_c;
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

    ePermCoef = -2 * mScale * rInvVec[3];
    eUIndCoef = -2 * rInvVec[3] * thole_d0;
    eUInpCoef = -2 * rInvVec[3] * thole_d0;
    dPermCoef = 3 * mScale * rInvVec[4];
    dUIndCoef = 6 * rInvVec[4] * dthole_d0;
    dUInpCoef = 6 * rInvVec[4] * dthole_d0;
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
    dPermCoef = -(real) 1.5 * mScale * rInvVec[4];
    dUIndCoef = -3 * rInvVec[4] * dthole_d1;
    dUInpCoef = -3 * rInvVec[4] * dthole_d1;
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
    dPermCoef = -(real) 1.5 * mScale * rInvVec[4];
    Vij[0] += ePermCoef * qiQJ[4];
    Vji[4] = ePermCoef * qiQI[0];
    VijR[0] += dPermCoef * qiQJ[4];
    VjiR[4] = dPermCoef * qiQI[0];
    Vij[4] = ePermCoef * qiQJ[0];
    Vji[0] += ePermCoef * qiQI[4];
    VijR[4] = dPermCoef * qiQJ[0];
    VjiR[0] += dPermCoef * qiQI[4];

    ePermCoef = mScale * rInvVec[4] * 3;
    eUIndCoef = rInvVec[4] * 3 * thole_q0;
    eUInpCoef = rInvVec[4] * 3 * thole_q0;
    dPermCoef = -6 * mScale * rInvVec[5];
    dUIndCoef = -12 * rInvVec[5] * dthole_q0;
    dUInpCoef = -12 * rInvVec[5] * dthole_q0;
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
    dPermCoef = 2 * sqrtThree * mScale * rInvVec[5];
    dUIndCoef = 4 * sqrtThree * rInvVec[5] * dthole_q1;
    dUInpCoef = 4 * sqrtThree * rInvVec[5] * dthole_q1;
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

    ePermCoef = 6 * mScale * rInvVec[5];
    dPermCoef = -15 * mScale * rInvVec[6];
    Vij[4] += ePermCoef * qiQJ[4];
    Vji[4] += ePermCoef * qiQI[4];
    VijR[4] += dPermCoef * qiQJ[4];
    VjiR[4] += dPermCoef * qiQI[4];
    ePermCoef = -4 * mScale * rInvVec[5];
    dPermCoef = 10 * mScale * rInvVec[6];
    Vij[5] += ePermCoef * qiQJ[5];
    Vji[5] += ePermCoef * qiQI[5];
    VijR[5] += dPermCoef * qiQJ[5];
    VjiR[5] += dPermCoef * qiQI[5];
    Vij[6] += ePermCoef * qiQJ[6];
    Vji[6] += ePermCoef * qiQI[6];
    VijR[6] += dPermCoef * qiQJ[6];
    VjiR[6] += dPermCoef * qiQI[6];
    ePermCoef = mScale * rInvVec[5];
    dPermCoef = -(real) 2.5 * mScale * rInvVec[6];
    Vij[7] = ePermCoef * qiQJ[7];
    Vji[7] = ePermCoef * qiQI[7];
    VijR[7] = dPermCoef * qiQJ[7];
    VjiR[7] = dPermCoef * qiQI[7];
    Vij[8] = ePermCoef * qiQJ[8];
    Vji[8] = ePermCoef * qiQI[8];
    VijR[8] = dPermCoef * qiQJ[8];
    VjiR[8] = dPermCoef * qiQI[8];

    real energy = (real) 0.5 * (qiQI[0] * Vij[0] + qiQJ[0] * Vji[0]);
    real fIZ = qiQI[0] * VijR[0];
    real fJZ = qiQJ[0] * VjiR[0];
    real EIX = 0, EIY = 0, EIZ = 0, EJX = 0, EJY = 0, EJZ = 0;
    for (int i = 1; i < 9; ++i) {
        energy += (real) 0.5 * (qiQI[i] * Vij[i] + qiQJ[i] * Vji[i]);
        fIZ += qiQI[i] * VijR[i];
        fJZ += qiQJ[i] * VjiR[i];
        EIX += qiQIX[i] * Vij[i];
        EIY += qiQIY[i] * Vij[i];
        EIZ += qiQIZ[i] * Vij[i];
        EJX += qiQJX[i] * Vji[i];
        EJY += qiQJY[i] * Vji[i];
        EJZ += qiQJZ[i] * Vji[i];
    }

    real iEIX = qiUinpI[2] * Vijp[0] + qiUindI[2] * Vijd[0] -
                qiUinpI[0] * Vijp[2] - qiUindI[0] * Vijd[2];
    real iEJX = qiUinpJ[2] * Vjip[0] + qiUindJ[2] * Vjid[0] -
                qiUinpJ[0] * Vjip[2] - qiUindJ[0] * Vjid[2];
    real iEIY = qiUinpI[0] * Vijp[1] + qiUindI[0] * Vijd[1] -
                qiUinpI[1] * Vijp[0] - qiUindI[1] * Vijd[0];
    real iEJY = qiUinpJ[0] * Vjip[1] + qiUindJ[0] * Vjid[1] -
                qiUinpJ[1] * Vjip[0] - qiUindJ[1] * Vjid[0];

    const real qiForce[3] = {rInv * (EIY + EJY + iEIY + iEJY),
                             -rInv * (EIX + EJX + iEIX + iEJX), -(fJZ + fIZ)};
    const real qiTorqueI[3] = {-EIX, -EIY, -EIZ};
    const real qiTorqueJ[3] = {-EJX, -EJY, -EJZ};

    real forceOut[3], torqueIOut[3], torqueJOut[3];
    for (int ii = 0; ii < 3; ii++) {
        real forceVal = 0;
        real torqueIVal = 0;
        real torqueJVal = 0;
        for (int jj = 0; jj < 3; jj++) {
            forceVal += forceRotationMatrix[ii][jj] * qiForce[jj];
            torqueIVal += forceRotationMatrix[ii][jj] * qiTorqueI[jj];
            torqueJVal += forceRotationMatrix[ii][jj] * qiTorqueJ[jj];
        }
        torqueIOut[ii] = torqueIVal;
        torqueJOut[ii] = torqueJVal;
        forceOut[ii] = -forceVal;
    }
    force_i = av(forceOut[0], forceOut[1], forceOut[2]);
    torque_i = av(torqueIOut[0], torqueIOut[1], torqueIOut[2]);
    torque_j = av(torqueJOut[0], torqueJOut[1], torqueJOut[2]);
    // field = -R^T Vijd，R[m][k] = qiRotationMatrix1[m][perm(k)]，perm = (1, 2, 0)
    real fieldIOut[3], fieldJOut[3];
    for (int k = 0; k < 3; k++) {
        const int col = k == 2 ? 0 : k + 1;
        real fieldIVal = 0;
        real fieldJVal = 0;
        for (int m = 0; m < 3; m++) {
            fieldIVal -= qiRotationMatrix1[m][col] * Vijd[m];
            fieldJVal -= qiRotationMatrix1[m][col] * Vjid[m];
        }
        fieldIOut[k] = fieldIVal;
        fieldJOut[k] = fieldJVal;
    }
    field_i = av(fieldIOut[0], fieldIOut[1], fieldIOut[2]);
    field_j = av(fieldJOut[0], fieldJOut[1], fieldJOut[2]);
    return energy;
}
)CUDA";
}

auto GetPairSource() -> std::string {
    return R"CUDA(
__device__ inline void amoebaAddTorque(unsigned long long *torqueBuffers,
                                       int particle, int numAtoms, avec3 t) {
    atomicAdd(&torqueBuffers[particle], modifyRealToFixedPoint(t.x));
    atomicAdd(&torqueBuffers[particle+numAtoms], modifyRealToFixedPoint(t.y));
    atomicAdd(&torqueBuffers[particle+2*numAtoms], modifyRealToFixedPoint(t.z));
}

__device__ inline void amoebaAddField(unsigned long long *fieldBuffers,
                                      int particle, int numAtoms, avec3 f) {
    atomicAdd(&fieldBuffers[particle], modifyRealToFixedPoint(f.x));
    atomicAdd(&fieldBuffers[particle+numAtoms], modifyRealToFixedPoint(f.y));
    atomicAdd(&fieldBuffers[particle+2*numAtoms], modifyRealToFixedPoint(f.z));
}

// 每个非键对一个线程（grid-stride）：累加片段间永久多极场。
// 场与诱导偶极无关，inducedDipoles 只为复用 amoebaComputeMultipolePair
extern "C" __global__ void modAmoebaPermanentField(
        unsigned long long* __restrict__ fieldBuffers,
        const real4* __restrict__ positions,
        const real* __restrict__ labMultipoles,
        const real* __restrict__ inducedDipoles,
        const real* __restrict__ siteDamping,
        const int2* __restrict__ pairIndices,
        int numPairs, int numAtoms) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < numPairs;
         index += blockDim.x * gridDim.x) {
        const int2 pair = pairIndices[index];
        const int i = pair.x;
        const int j = pair.y;
        avec3 force_i, torque_i, torque_j, field_i, field_j;
        amoebaComputeMultipolePair(
            av(positions[i]), av(positions[j]),
            labMultipoles + AMOEBA_MULTIPOLE_SIZE*i,
            labMultipoles + AMOEBA_MULTIPOLE_SIZE*j,
            inducedDipoles + 3*i, inducedDipoles + 3*j,
            siteDamping[2*i], siteDamping[2*j],
            siteDamping[2*i+1], siteDamping[2*j+1], (real) 1,
            force_i, torque_i, torque_j, field_i, field_j);
        amoebaAddField(fieldBuffers, i, numAtoms, field_i);
        amoebaAddField(fieldBuffers, j, numAtoms, field_j);
    }
}

// 每个溶质原子一个线程：nu = alpha G / kc
extern "C" __global__ void modAmoebaInduceDirect(
        const unsigned long long* __restrict__ fieldBuffers,
        const real* __restrict__ polarity,
        real* __restrict__ inducedDipoles,
        int numAtoms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numAtoms)
        return;
    const real scale =
        (real) (1.0/4294967296.0) * polarity[i] / (real) AMOEBA_INV_4PI_EPSILON0;
    inducedDipoles[3*i] = scale * (real) ((long long) fieldBuffers[i]);
    inducedDipoles[3*i+1] = scale * (real) ((long long) fieldBuffers[i+numAtoms]);
    inducedDipoles[3*i+2] = scale * (real) ((long long) fieldBuffers[i+2*numAtoms]);
}

// ---- mutual SCF：预条件共轭梯度解 A nu = G，A = kc alpha^-1 - T ----
// G 只含 S 上的永久场，T 含溶质的全部原子对（完整溶质的极化矩阵）。
// 与 ReferenceModAmoebaKernel::solveMutualDipoles 逐步对应。向量按 3*i+c 存放；
// 标量状态 scfState 留在设备上，主机每批迭代下载一次：
//   AMOEBA_SCF_RZ：r·z；AMOEBA_SCF_RMS：z 的 RMS（Debye）；
//   AMOEBA_SCF_STATUS：0 迭代中，1 已收敛，-1 A 非正定（p·Ap <= 0），
//                      -2 超过最大迭代数，-3 p·Ap 为 NaN/Inf（场按定点累加，
//                      坐标中的 NaN 可能变成有限的大数，未必走到 -3）；
//   AMOEBA_SCF_ITERATIONS：已完成的迭代数；
//   AMOEBA_SCF_RESIDUAL_ENERGY：-nu·r / 2，F[nu] 与成对公式能量之差。
// 状态非 0 时 modAmoebaDipoleField 与 modAmoebaScfStep 直接返回，因此主机可以
// 一次排入多步迭代，收敛后的多余迭代不改变结果。
#define AMOEBA_SCF_RZ 0
#define AMOEBA_SCF_RMS 1
#define AMOEBA_SCF_STATUS 2
#define AMOEBA_SCF_ITERATIONS 3
#define AMOEBA_SCF_RESIDUAL_ENERGY 4

__device__ inline double amoebaFieldValue(
        const unsigned long long* __restrict__ fieldBuffers, int k, int numAtoms) {
    return (double) ((long long) fieldBuffers[(k % 3) * numAtoms + k / 3]) /
           4294967296.0;
}

// q = A p 的一个分量；alpha = 0 的原子 p 恒为零，只剩 -T p
__device__ inline double amoebaApplyA(double alpha, double p, double tp) {
    return alpha > 0 ? (double) AMOEBA_INV_4PI_EPSILON0 * p / alpha - tp : -tp;
}

// 单 block 求和：每个线程的 values[0..2] 换成全 block 的和
__device__ void amoebaScfBlockSum(double *values) {
    __shared__ double buffer[3][AMOEBA_SCF_BLOCK_SIZE];
    for (int c = 0; c < 3; ++c)
        buffer[c][threadIdx.x] = values[c];
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            for (int c = 0; c < 3; ++c)
                buffer[c][threadIdx.x] += buffer[c][threadIdx.x + stride];
        __syncthreads();
    }
    for (int c = 0; c < 3; ++c)
        values[c] = buffer[c][0];
    __syncthreads();
}

__device__ inline void amoebaScfFinish(double *scfState, const double *sums,
                                       int numAtoms, int iterations,
                                       double targetEpsilon, int maxIterations) {
    const double rms =
        sqrt(sums[1] / numAtoms) * (double) AMOEBA_DEBYE_PER_E_NM;
    scfState[AMOEBA_SCF_RZ] = sums[0];
    scfState[AMOEBA_SCF_RMS] = rms;
    scfState[AMOEBA_SCF_ITERATIONS] = iterations;
    scfState[AMOEBA_SCF_RESIDUAL_ENERGY] = -0.5 * sums[2];
    scfState[AMOEBA_SCF_STATUS] =
        rms < targetEpsilon ? 1 : (iterations >= maxIterations ? -2 : 0);
}

// 溶质的每个原子对一个线程（grid-stride）：累加 T dipoles。pairIndices 为
// 溶质全部 N(N-1)/2 个原子对，不做共价排除或缩放（与 OpenMM 原生诱导场一致）。
// scfState 为空时无条件计算（SCF 初值），否则 SCF 结束后直接返回
extern "C" __global__ void modAmoebaDipoleField(
        unsigned long long* __restrict__ fieldBuffers,
        const real4* __restrict__ positions,
        const real* __restrict__ dipoles,
        const real* __restrict__ siteDamping,
        const int2* __restrict__ pairIndices,
        const double* __restrict__ scfState,
        int numPairs, int numAtoms) {
    if (scfState != NULL && scfState[AMOEBA_SCF_STATUS] != 0)
        return;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < numPairs;
         index += blockDim.x * gridDim.x) {
        const int2 pair = pairIndices[index];
        const int i = pair.x;
        const int j = pair.y;
        avec3 field_i, field_j;
        amoebaComputeDipoleFieldPair(
            av(positions[i]), av(positions[j]),
            av(dipoles[3*i], dipoles[3*i+1], dipoles[3*i+2]),
            av(dipoles[3*j], dipoles[3*j+1], dipoles[3*j+2]),
            siteDamping[2*i], siteDamping[2*j],
            siteDamping[2*i+1], siteDamping[2*j+1], field_i, field_j);
        amoebaAddField(fieldBuffers, i, numAtoms, field_i);
        amoebaAddField(fieldBuffers, j, numAtoms, field_j);
    }
}

// 单 block：fieldBuffers = G + T nu（nu 为上一步的诱导偶极），
// r = G - A nu，z = alpha r / kc，p = z；清零场缓冲供迭代使用
extern "C" __global__ void modAmoebaScfInit(
        unsigned long long* __restrict__ fieldBuffers,
        const real* __restrict__ polarity,
        const real* __restrict__ dipoles,
        real* __restrict__ residual,
        real* __restrict__ direction,
        double* __restrict__ scfState,
        int numAtoms, double targetEpsilon, int maxIterations) {
    double sums[3] = {0, 0, 0}; // r·z, z·z, nu·r
    for (int k = threadIdx.x; k < 3*numAtoms; k += blockDim.x) {
        const double alpha = polarity[k / 3];
        const double nu = dipoles[k];
        const double r =
            amoebaFieldValue(fieldBuffers, k, numAtoms) - amoebaApplyA(alpha, nu, 0);
        const double z = alpha * r / (double) AMOEBA_INV_4PI_EPSILON0;
        residual[k] = r;
        direction[k] = z;
        sums[0] += r * z;
        sums[1] += z * z;
        sums[2] += nu * r;
        fieldBuffers[(k % 3) * numAtoms + k / 3] = 0;
    }
    amoebaScfBlockSum(sums);
    if (threadIdx.x == 0)
        amoebaScfFinish(scfState, sums, numAtoms, 0, targetEpsilon,
                        maxIterations);
}

// 单 block：一步共轭梯度，fieldBuffers = T p；结束时清零场缓冲
extern "C" __global__ void modAmoebaScfStep(
        unsigned long long* __restrict__ fieldBuffers,
        const real* __restrict__ polarity,
        real* __restrict__ dipoles,
        real* __restrict__ residual,
        real* __restrict__ direction,
        double* __restrict__ scfState,
        int numAtoms, double targetEpsilon, int maxIterations) {
    if (scfState[AMOEBA_SCF_STATUS] != 0)
        return;
    const double rz = scfState[AMOEBA_SCF_RZ];
    const int iterations = (int) scfState[AMOEBA_SCF_ITERATIONS] + 1;

    double sums[3] = {0, 0, 0};
    for (int k = threadIdx.x; k < 3*numAtoms; k += blockDim.x) {
        const double p = direction[k];
        sums[0] += p * amoebaApplyA(polarity[k / 3], p,
                                    amoebaFieldValue(fieldBuffers, k, numAtoms));
    }
    amoebaScfBlockSum(sums);
    const double pq = sums[0];
    // 先查非有限值：pq = +Inf 时 pq > 0 成立，不能靠非正定分支捕获
    if (!isfinite(pq) || pq <= 0) {
        if (threadIdx.x == 0)
            scfState[AMOEBA_SCF_STATUS] = isfinite(pq) ? -1 : -3;
        return;
    }
    const double step = rz / pq;

    sums[0] = sums[1] = sums[2] = 0;
    for (int k = threadIdx.x; k < 3*numAtoms; k += blockDim.x) {
        const double alpha = polarity[k / 3];
        const double p = direction[k];
        const double q =
            amoebaApplyA(alpha, p, amoebaFieldValue(fieldBuffers, k, numAtoms));
        const double nu = dipoles[k] + step * p;
        const double r = residual[k] - step * q;
        const double z = alpha * r / (double) AMOEBA_INV_4PI_EPSILON0;
        dipoles[k] = nu;
        residual[k] = r;
        sums[0] += r * z;
        sums[1] += z * z;
        sums[2] += nu * r;
    }
    amoebaScfBlockSum(sums);
    const double beta = sums[0] / rz;

    for (int k = threadIdx.x; k < 3*numAtoms; k += blockDim.x) {
        const double z =
            polarity[k / 3] * residual[k] / (double) AMOEBA_INV_4PI_EPSILON0;
        direction[k] = z + beta * direction[k];
        fieldBuffers[(k % 3) * numAtoms + k / 3] = 0;
    }
    if (threadIdx.x == 0)
        amoebaScfFinish(scfState, sums, numAtoms, iterations, targetEpsilon,
                        maxIterations);
}

// S 中每个非键对一个线程（grid-stride）：永久–永久、永久–诱导静电（含力矩）
// 与 vdW；诱导偶极之间的力不在这里，见 modAmoebaInducedPairs
extern "C" __global__ void modAmoebaPairs(
        unsigned long long* __restrict__ forceBuffers,
        unsigned long long* __restrict__ torqueBuffers,
        mixed* __restrict__ energyBuffer,
        const real4* __restrict__ positions,
        const real4* __restrict__ vdwPositions,
        const real* __restrict__ labMultipoles,
        const real* __restrict__ inducedDipoles,
        const real* __restrict__ siteDamping,
        const int* __restrict__ vdwParent,
        const real* __restrict__ vdwReduction,
        const int* __restrict__ atomMap,
        const int2* __restrict__ pairIndices,
        const real* __restrict__ pairParams,
        int numPairs, int numAtoms, int paddedNumAtoms,
        int includeForces, int includeEnergy) {
    const int threadIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    mixed threadEnergy = 0;
    for (int index = threadIndex; index < numPairs; index += stride) {
        const int2 pair = pairIndices[index];
        const int i = pair.x;
        const int j = pair.y;

        avec3 force_i, torque_i, torque_j, field_i, field_j;
        const real multipoleEnergy = amoebaComputeMultipolePair(
            av(positions[i]), av(positions[j]),
            labMultipoles + AMOEBA_MULTIPOLE_SIZE*i,
            labMultipoles + AMOEBA_MULTIPOLE_SIZE*j,
            inducedDipoles + 3*i, inducedDipoles + 3*j,
            siteDamping[2*i], siteDamping[2*j],
            siteDamping[2*i+1], siteDamping[2*j+1], pairParams[3*index+2],
            force_i, torque_i, torque_j, field_i, field_j);

        avec3 vdw_force_i;
        const real vdwEnergy = amoebaComputeVdw(
            av(vdwPositions[i]) - av(vdwPositions[j]),
            pairParams[3*index+1], pairParams[3*index], vdw_force_i);

        if (includeForces) {
            amoebaAddForce(forceBuffers, atomMap[i], paddedNumAtoms, force_i);
            amoebaAddForce(forceBuffers, atomMap[j], paddedNumAtoms, -force_i);
            amoebaAddTorque(torqueBuffers, i, numAtoms, torque_i);
            amoebaAddTorque(torqueBuffers, j, numAtoms, torque_j);
            amoebaAddVdwForce(forceBuffers, atomMap, vdwParent, vdwReduction,
                              i, paddedNumAtoms, vdw_force_i);
            amoebaAddVdwForce(forceBuffers, atomMap, vdwParent, vdwReduction,
                              j, paddedNumAtoms, -vdw_force_i);
        }
        threadEnergy += multipoleEnergy + vdwEnergy;
    }
    if (includeEnergy && threadIndex < numPairs)
        energyBuffer[threadIndex] += threadEnergy;
}

// 溶质的每个原子对一个线程（grid-stride，pairIndices 为全部 N(N-1)/2 对）：
// mutual 极化的诱导–诱导力，S 上不另算。只累加力：这部分能量已含在
// -nu·G / 2 与 SCF 残差项中
extern "C" __global__ void modAmoebaInducedPairs(
        unsigned long long* __restrict__ forceBuffers,
        const real4* __restrict__ positions,
        const real* __restrict__ inducedDipoles,
        const real* __restrict__ siteDamping,
        const int* __restrict__ atomMap,
        const int2* __restrict__ pairIndices,
        int numPairs, int paddedNumAtoms) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < numPairs;
         index += blockDim.x * gridDim.x) {
        const int2 pair = pairIndices[index];
        const int i = pair.x;
        const int j = pair.y;
        const avec3 force_i = amoebaComputeInducedDipolePairForce(
            av(positions[i]), av(positions[j]),
            av(inducedDipoles[3*i], inducedDipoles[3*i+1], inducedDipoles[3*i+2]),
            av(inducedDipoles[3*j], inducedDipoles[3*j+1], inducedDipoles[3*j+2]),
            siteDamping[2*i], siteDamping[2*j],
            siteDamping[2*i+1], siteDamping[2*j+1]);
        amoebaAddForce(forceBuffers, atomMap[i], paddedNumAtoms, force_i);
        amoebaAddForce(forceBuffers, atomMap[j], paddedNumAtoms, -force_i);
    }
}
)CUDA";
}

} // namespace

auto Modify::GetCudaModAmoebaSource() -> std::string {
    return GetVectorSource() + GetGatherSource() + GetLocalFrameSource() +
           GetVdwSource() + GetElectrostaticSource() + GetPairSource();
}
