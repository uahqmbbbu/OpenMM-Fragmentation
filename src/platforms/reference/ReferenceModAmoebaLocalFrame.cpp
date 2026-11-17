#include "ReferenceModAmoebaLocalFrame.h"

#include <algorithm>
#include <cmath>

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/OpenMMException.h>

namespace {
using OpenMM::AmoebaMultipoleForce;
using OpenMM::Vec3;

// 原地归一化并返回原长度
auto Normalize(Vec3 &value) -> double {
    const double norm = std::sqrt(value.dot(value));
    if (norm == 0.0) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: encountered a singular multipole frame");
    }
    value /= norm;
    return norm;
}

// ZOnly 坐标系的 x 参考方向：取与单位 z 轴不接近平行的坐标轴
auto ZOnlyReferenceAxis(const Vec3 &unit_z) -> Vec3 {
    return std::abs(unit_z[0]) < 0.866 ? Vec3(1.0, 0.0, 0.0)
                                       : Vec3(0.0, 1.0, 0.0);
}

// 两个单位向量夹角的正弦
auto SinBetween(const Vec3 &a, const Vec3 &b) -> double {
    return std::sqrt(std::max(0.0, 1.0 - std::pow(a.dot(b), 2)));
}
} // namespace

auto Modify::amoeba::RotateToLabFrame(const MultipoleSite &site, int particle,
                                      const std::vector<Vec3> &positions)
    -> Multipole {
    auto result = site.local;
    if (site.axis_type == AmoebaMultipoleForce::ZThenX && site.atom_y >= 0) {
        const auto delta_ad = positions[particle] - positions[site.atom_y];
        const auto delta_bd = positions[site.atom_z] - positions[site.atom_y];
        const auto delta_cd = positions[site.atom_x] - positions[site.atom_y];
        if (delta_bd.cross(delta_cd).dot(delta_ad) < 0.0) {
            result.dipole[1] *= -1.0;
            result.quadrupole[1] *= -1.0;
            result.quadrupole[3] *= -1.0;
            result.quadrupole[5] *= -1.0;
            result.quadrupole[7] *= -1.0;
        }
    }

    if (site.atom_z < 0 || site.axis_type == AmoebaMultipoleForce::NoAxisType) {
        return result;
    }

    auto vector_z = positions[site.atom_z] - positions[particle];
    Normalize(vector_z);
    Vec3 vector_x;
    Vec3 vector_y;
    if (site.axis_type == AmoebaMultipoleForce::ZOnly) {
        vector_x = ZOnlyReferenceAxis(vector_z);
    } else {
        vector_x = positions[site.atom_x] - positions[particle];
        if (site.axis_type == AmoebaMultipoleForce::Bisector) {
            Normalize(vector_x);
            vector_z += vector_x;
            Normalize(vector_z);
        } else if (site.axis_type == AmoebaMultipoleForce::ZBisect ||
                   site.axis_type == AmoebaMultipoleForce::ThreeFold) {
            Normalize(vector_x);
            vector_y = positions[site.atom_y] - positions[particle];
            Normalize(vector_y);
            if (site.axis_type == AmoebaMultipoleForce::ZBisect) {
                vector_x += vector_y;
                Normalize(vector_x);
            } else {
                vector_z += vector_x + vector_y;
                Normalize(vector_z);
            }
        }
    }

    vector_x -= vector_z * vector_z.dot(vector_x);
    Normalize(vector_x);
    vector_y = vector_z.cross(vector_x);
    const std::array<Vec3, 3> rotation{vector_x, vector_y, vector_z};

    const auto local_dipole = result.dipole;
    for (int a = 0; a < 3; ++a) {
        result.dipole[a] = 0.0;
        for (int b = 0; b < 3; ++b) {
            result.dipole[a] += rotation[b][a] * local_dipole[b];
        }
    }

    const auto local_quadrupole = result.quadrupole;
    result.quadrupole.fill(0.0);
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            for (int c = 0; c < 3; ++c) {
                for (int d = 0; d < 3; ++d) {
                    result.quadrupole[3 * a + b] += rotation[c][a] *
                                                    rotation[d][b] *
                                                    local_quadrupole[3 * c + d];
                }
            }
        }
    }
    return result;
}

auto Modify::amoeba::MapTorqueToForces(const MultipoleSite &site, int particle,
                                       const std::vector<Vec3> &positions,
                                       const Vec3 &torque,
                                       std::vector<Vec3> &forces) -> void {
    if (site.axis_type == AmoebaMultipoleForce::NoAxisType) { return; }

    auto vector_u = positions[site.atom_z] - positions[particle];
    // ZOnly 可能没有 x 轴原子（atom_x == -1，OpenMM Reference 会越界读取），
    // 改用与 RotateToLabFrame 相同的参考方向；轴对称多极矩下结果与 V 的选取无关
    auto vector_v =
        site.atom_x < 0
            ? ZOnlyReferenceAxis(vector_u / std::sqrt(vector_u.dot(vector_u)))
            : positions[site.atom_x] - positions[particle];
    Vec3 vector_w;
    if (site.atom_y >= 0 &&
        (site.axis_type == AmoebaMultipoleForce::ZBisect ||
         site.axis_type == AmoebaMultipoleForce::ThreeFold)) {
        vector_w = positions[site.atom_y] - positions[particle];
    } else {
        vector_w = vector_u.cross(vector_v);
    }

    const double norm_u = Normalize(vector_u);
    const double norm_v = Normalize(vector_v);
    const double norm_w = Normalize(vector_w);
    auto vector_uv = vector_v.cross(vector_u);
    auto vector_uw = vector_w.cross(vector_u);
    auto vector_vw = vector_w.cross(vector_v);
    Normalize(vector_uv);
    Normalize(vector_uw);
    Normalize(vector_vw);

    const double dphi_u = -vector_u.dot(torque);
    const double dphi_v = -vector_v.dot(torque);
    const double dphi_w = -vector_w.dot(torque);
    const double sin_uv = SinBetween(vector_u, vector_v);

    if (site.axis_type == AmoebaMultipoleForce::ZThenX ||
        site.axis_type == AmoebaMultipoleForce::Bisector) {
        const double factor1 = dphi_v / (norm_u * sin_uv);
        double factor2 = dphi_w / norm_u;
        const double factor3 = -dphi_u / (norm_v * sin_uv);
        double factor4 = 0.0;
        if (site.axis_type == AmoebaMultipoleForce::Bisector) {
            factor2 *= 0.5;
            factor4 = 0.5 * dphi_w / norm_v;
        }
        const auto force_u = vector_uv * factor1 + vector_uw * factor2;
        const auto force_v = vector_uv * factor3 + vector_vw * factor4;
        forces[site.atom_z] -= force_u;
        forces[site.atom_x] -= force_v;
        forces[particle] += force_u + force_v;
        return;
    }

    if (site.axis_type == AmoebaMultipoleForce::ZOnly) {
        const auto force_u = vector_uv * (dphi_v / (norm_u * sin_uv)) +
                             vector_uw * (dphi_w / norm_u);
        forces[site.atom_z] -= force_u;
        forces[particle] += force_u;
        return;
    }

    if (site.axis_type == AmoebaMultipoleForce::ZBisect) {
        auto vector_r = vector_v + vector_w;
        auto vector_s = vector_u.cross(vector_r);
        Normalize(vector_r);
        Normalize(vector_s);
        auto vector_ur = vector_r.cross(vector_u);
        auto vector_us = vector_s.cross(vector_u);
        auto vector_vs = vector_s.cross(vector_v);
        auto vector_ws = vector_s.cross(vector_w);
        Normalize(vector_ur);
        Normalize(vector_us);
        Normalize(vector_vs);
        Normalize(vector_ws);

        const double sin_ur = SinBetween(vector_u, vector_r);
        auto t1 = vector_v - vector_s * vector_v.dot(vector_s);
        auto t2 = vector_w - vector_s * vector_w.dot(vector_s);
        Normalize(t1);
        Normalize(t2);
        const double sin_ut =
            SinBetween(vector_u, t1) + SinBetween(vector_u, t2);
        const double dphi_r = -vector_r.dot(torque);
        const double dphi_s = -vector_s.dot(torque);

        const auto force_u = vector_ur * (dphi_r / (norm_u * sin_ur)) +
                             vector_us * (dphi_s / norm_u);
        const auto force_v = (vector_s * SinBetween(vector_v, vector_s) -
                              t1 * vector_v.dot(vector_s)) *
                             (dphi_u / (norm_v * sin_ut));
        const auto force_w = (vector_s * SinBetween(vector_w, vector_s) -
                              t2 * vector_w.dot(vector_s)) *
                             (dphi_u / (norm_w * sin_ut));
        forces[site.atom_z] -= force_u;
        forces[site.atom_x] -= force_v;
        forces[site.atom_y] -= force_w;
        forces[particle] += force_u + force_v + force_w;
        return;
    }

    if (site.axis_type == AmoebaMultipoleForce::ThreeFold) {
        const double sin_uw = SinBetween(vector_u, vector_w);
        const double sin_vw = SinBetween(vector_v, vector_w);
        auto force_u = vector_uw * (dphi_w / (norm_u * sin_uw)) +
                       vector_uv * (dphi_v / (norm_u * sin_uv)) -
                       vector_uw * (dphi_u / (norm_u * sin_uw)) -
                       vector_uv * (dphi_u / (norm_u * sin_uv));
        auto force_v = vector_vw * (dphi_w / (norm_v * sin_vw)) -
                       vector_uv * (dphi_u / (norm_v * sin_uv)) -
                       vector_vw * (dphi_v / (norm_v * sin_vw)) +
                       vector_uv * (dphi_v / (norm_v * sin_uv));
        auto force_w = -vector_uw * (dphi_u / (norm_w * sin_uw)) -
                       vector_vw * (dphi_v / (norm_w * sin_vw)) +
                       vector_uw * (dphi_w / (norm_w * sin_uw)) +
                       vector_vw * (dphi_w / (norm_w * sin_vw));
        force_u /= 3.0;
        force_v /= 3.0;
        force_w /= 3.0;
        forces[site.atom_z] -= force_u;
        forces[site.atom_x] -= force_v;
        forces[site.atom_y] -= force_w;
        forces[particle] += force_u + force_v + force_w;
        return;
    }

    throw OpenMM::OpenMMException("ModAmoeba: unsupported multipole axis type");
}
