#include "ReferenceModAmoebaKernel.h"

#include <algorithm>
#include <cmath>

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/OpenMMException.h>

namespace {
auto Dot(const OpenMM::Vec3 &a, const OpenMM::Vec3 &b) -> double {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

auto Cross(const OpenMM::Vec3 &a, const OpenMM::Vec3 &b) -> OpenMM::Vec3 {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

auto Normalize(OpenMM::Vec3 &value) -> double {
    const double norm = std::sqrt(Dot(value, value));
    if (norm == 0.0) {
        throw OpenMM::OpenMMException(
            "ModAmoeba: encountered a singular multipole frame");
    }
    value /= norm;
    return norm;
}
} // namespace

auto Modify::ReferenceModAmoebaKernel::toLabFrame(
    const MultipoleFrame &frame, int particle,
    const std::vector<OpenMM::Vec3> &positions) const -> Multipole {
    auto result = frame.local;
    if (frame.axis_type == OpenMM::AmoebaMultipoleForce::ZThenX &&
        frame.atom_y >= 0) {
        const auto delta_ad = positions[particle] - positions[frame.atom_y];
        const auto delta_bd = positions[frame.atom_z] - positions[frame.atom_y];
        const auto delta_cd = positions[frame.atom_x] - positions[frame.atom_y];
        if (Dot(Cross(delta_bd, delta_cd), delta_ad) < 0.0) {
            result.dipole[1] *= -1.0;
            result.quadrupole[1] *= -1.0;
            result.quadrupole[3] *= -1.0;
            result.quadrupole[5] *= -1.0;
            result.quadrupole[7] *= -1.0;
        }
    }

    if (frame.atom_z < 0 ||
        frame.axis_type == OpenMM::AmoebaMultipoleForce::NoAxisType) {
        return result;
    }

    auto vector_z = positions[frame.atom_z] - positions[particle];
    Normalize(vector_z);
    OpenMM::Vec3 vector_x;
    OpenMM::Vec3 vector_y;
    if (frame.axis_type == OpenMM::AmoebaMultipoleForce::ZOnly) {
        vector_x = std::abs(vector_z[0]) < 0.866 ? OpenMM::Vec3(1.0, 0.0, 0.0)
                                                 : OpenMM::Vec3(0.0, 1.0, 0.0);
    } else {
        vector_x = positions[frame.atom_x] - positions[particle];
        if (frame.axis_type == OpenMM::AmoebaMultipoleForce::Bisector) {
            Normalize(vector_x);
            vector_z += vector_x;
            Normalize(vector_z);
        } else if (frame.axis_type == OpenMM::AmoebaMultipoleForce::ZBisect ||
                   frame.axis_type == OpenMM::AmoebaMultipoleForce::ThreeFold) {
            Normalize(vector_x);
            vector_y = positions[frame.atom_y] - positions[particle];
            Normalize(vector_y);
            if (frame.axis_type == OpenMM::AmoebaMultipoleForce::ZBisect) {
                vector_x += vector_y;
                Normalize(vector_x);
            } else {
                vector_z += vector_x + vector_y;
                Normalize(vector_z);
            }
        }
    }

    vector_x -= vector_z * Dot(vector_z, vector_x);
    Normalize(vector_x);
    vector_y = Cross(vector_z, vector_x);
    const std::array<OpenMM::Vec3, 3> rotation{vector_x, vector_y, vector_z};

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

auto Modify::ReferenceModAmoebaKernel::addTorqueToForces(
    const MultipoleFrame &frame, int particle,
    const std::vector<OpenMM::Vec3> &positions, const OpenMM::Vec3 &torque,
    std::vector<OpenMM::Vec3> &forces) const -> void {
    if (frame.axis_type == OpenMM::AmoebaMultipoleForce::NoAxisType) { return; }

    auto vector_u = positions[frame.atom_z] - positions[particle];
    auto vector_v = positions[frame.atom_x] - positions[particle];
    OpenMM::Vec3 vector_w;
    if (frame.atom_y >= 0 &&
        (frame.axis_type == OpenMM::AmoebaMultipoleForce::ZBisect ||
         frame.axis_type == OpenMM::AmoebaMultipoleForce::ThreeFold)) {
        vector_w = positions[frame.atom_y] - positions[particle];
    } else {
        vector_w = Cross(vector_u, vector_v);
    }

    const double norm_u = Normalize(vector_u);
    const double norm_v = Normalize(vector_v);
    const double norm_w = Normalize(vector_w);
    auto vector_uv = Cross(vector_v, vector_u);
    auto vector_uw = Cross(vector_w, vector_u);
    auto vector_vw = Cross(vector_w, vector_v);
    Normalize(vector_uv);
    Normalize(vector_uw);
    Normalize(vector_vw);

    const double dphi_u = -Dot(vector_u, torque);
    const double dphi_v = -Dot(vector_v, torque);
    const double dphi_w = -Dot(vector_w, torque);
    const double sin_uv =
        std::sqrt(std::max(0.0, 1.0 - std::pow(Dot(vector_u, vector_v), 2)));

    if (frame.axis_type == OpenMM::AmoebaMultipoleForce::ZThenX ||
        frame.axis_type == OpenMM::AmoebaMultipoleForce::Bisector) {
        const double factor1 = dphi_v / (norm_u * sin_uv);
        double factor2 = dphi_w / norm_u;
        const double factor3 = -dphi_u / (norm_v * sin_uv);
        double factor4 = 0.0;
        if (frame.axis_type == OpenMM::AmoebaMultipoleForce::Bisector) {
            factor2 *= 0.5;
            factor4 = 0.5 * dphi_w / norm_v;
        }
        const auto force_u = vector_uv * factor1 + vector_uw * factor2;
        const auto force_v = vector_uv * factor3 + vector_vw * factor4;
        forces[frame.atom_z] -= force_u;
        forces[frame.atom_x] -= force_v;
        forces[particle] += force_u + force_v;
        return;
    }

    if (frame.axis_type == OpenMM::AmoebaMultipoleForce::ZOnly) {
        const auto force_u = vector_uv * (dphi_v / (norm_u * sin_uv)) +
                             vector_uw * (dphi_w / norm_u);
        forces[frame.atom_z] -= force_u;
        forces[particle] += force_u;
        return;
    }

    if (frame.axis_type == OpenMM::AmoebaMultipoleForce::ZBisect) {
        auto vector_r = vector_v + vector_w;
        auto vector_s = Cross(vector_u, vector_r);
        Normalize(vector_r);
        Normalize(vector_s);
        auto vector_ur = Cross(vector_r, vector_u);
        auto vector_us = Cross(vector_s, vector_u);
        auto vector_vs = Cross(vector_s, vector_v);
        auto vector_ws = Cross(vector_s, vector_w);
        Normalize(vector_ur);
        Normalize(vector_us);
        Normalize(vector_vs);
        Normalize(vector_ws);

        const double sin_ur = std::sqrt(
            std::max(0.0, 1.0 - std::pow(Dot(vector_u, vector_r), 2)));
        auto t1 = vector_v - vector_s * Dot(vector_v, vector_s);
        auto t2 = vector_w - vector_s * Dot(vector_w, vector_s);
        Normalize(t1);
        Normalize(t2);
        const double sin_ut =
            std::sqrt(std::max(0.0, 1.0 - std::pow(Dot(vector_u, t1), 2))) +
            std::sqrt(std::max(0.0, 1.0 - std::pow(Dot(vector_u, t2), 2)));
        const double dphi_r = -Dot(vector_r, torque);
        const double dphi_s = -Dot(vector_s, torque);

        const auto force_u = vector_ur * (dphi_r / (norm_u * sin_ur)) +
                             vector_us * (dphi_s / norm_u);
        const auto force_v =
            (vector_s * std::sqrt(std::max(
                            0.0, 1.0 - std::pow(Dot(vector_v, vector_s), 2))) -
             t1 * Dot(vector_v, vector_s)) *
            (dphi_u / (norm_v * sin_ut));
        const auto force_w =
            (vector_s * std::sqrt(std::max(
                            0.0, 1.0 - std::pow(Dot(vector_w, vector_s), 2))) -
             t2 * Dot(vector_w, vector_s)) *
            (dphi_u / (norm_w * sin_ut));
        forces[frame.atom_z] -= force_u;
        forces[frame.atom_x] -= force_v;
        forces[frame.atom_y] -= force_w;
        forces[particle] += force_u + force_v + force_w;
        return;
    }

    if (frame.axis_type == OpenMM::AmoebaMultipoleForce::ThreeFold) {
        const double sin_uw = std::sqrt(
            std::max(0.0, 1.0 - std::pow(Dot(vector_u, vector_w), 2)));
        const double sin_vw = std::sqrt(
            std::max(0.0, 1.0 - std::pow(Dot(vector_v, vector_w), 2)));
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
        forces[frame.atom_z] -= force_u;
        forces[frame.atom_x] -= force_v;
        forces[frame.atom_y] -= force_w;
        forces[particle] += force_u + force_v + force_w;
        return;
    }

    throw OpenMM::OpenMMException("ModAmoeba: unsupported multipole axis type");
}
