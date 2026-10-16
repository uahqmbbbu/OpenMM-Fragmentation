#pragma once

#include <iomanip>

#include "traj.h"
#include "unit.h"

#include <openmm/State.h>

namespace traj {

using OpenMM::Vec3;

inline auto TrajWriter::XYZ(const OpenMM::State &state, const int step)
    -> void {
    const std::vector<Vec3> &positions = state.getPositions();
    const auto n = positions.size();
    filestream << n << "\n";
    filestream << "step " << step << std::fixed;
    const double ep = state.getPotentialEnergy() / unit::EV2KJ;
    const double ek = state.getKineticEnergy() / unit::EV2KJ;
    const double et = ep + ek;
    filestream << "  "
               << "Ek: " << std::setw(12) << std::setprecision(7) << ek << " eV"
               << "  "
               << "Ep: " << std::setw(12) << std::setprecision(7) << ep << " eV"
               << "  "
               << "Et: " << std::setw(12) << std::setprecision(7) << et << " eV"
               << "\n";

    for (std::size_t i = 0; i < n; ++i) {
        // clang-format off
        filestream << std::setw(3) << std::left
            << elements[i]
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][0] * unit::NANOMETER2ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][1] * unit::NANOMETER2ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][2] * unit::NANOMETER2ANGSTROM << "\n";
        // clang-format on
    }
    filestream << std::flush;
}

inline auto TrajWriter::ExtXYZ(const OpenMM::State &state, const int step)
    -> void {
    const std::vector<Vec3> &positions = state.getPositions();
    const std::vector<Vec3> &forces = state.getForces();
    const auto n = positions.size();
    filestream << n << "\n";
    filestream << "step " << step << std::fixed;
    const double ep = state.getPotentialEnergy() / unit::EV2KJ;
    const double ek = state.getKineticEnergy() / unit::EV2KJ;
    const double et = ep + ek;
    filestream << "  "
               << "Ek: " << std::setw(12) << std::setprecision(7) << ek << " eV"
               << "  "
               << "Ep: " << std::setw(12) << std::setprecision(7) << ep << " eV"
               << "  "
               << "Et: " << std::setw(12) << std::setprecision(7) << et << " eV"
               << "\n";

    for (std::size_t i = 0; i < n; ++i) {
        // clang-format off
        filestream << std::setw(3) << std::left
            << elements[i]
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][0] * unit::NANOMETER2ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][1] * unit::NANOMETER2ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][2] * unit::NANOMETER2ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << forces[i][0] * unit::KJ_NANOMETER2EV_ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << forces[i][1] * unit::KJ_NANOMETER2EV_ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << forces[i][2] * unit::KJ_NANOMETER2EV_ANGSTROM << "\n";
        // clang-format on
    }
    filestream << std::flush;
}

inline auto TrajWriter::DCDHead() -> void {
    int32_t icontrol[20] = {0};
    icontrol[0] = 0;   // 帧数, 每帧回写
    icontrol[1] = 1;   // istart
    icontrol[2] = 1;   // nsavc
    icontrol[8] = 0;   // 自由原子数
    icontrol[19] = 24; // version

    const int32_t b84 = 84;
    filestream.write(reinterpret_cast<const char *>(&b84), 4);
    filestream.write("CORD", 4);
    filestream.write(reinterpret_cast<const char *>(icontrol), 80);
    filestream.write(reinterpret_cast<const char *>(&b84), 4);

    const int32_t ntitle = 2;
    char title[160] = {0};
    std::snprintf(title, 80, "OpenMM-Fragmentation DCD");
    std::snprintf(title + 80, 80, "Frame range applied");

    const int32_t b164 = 164;
    filestream.write(reinterpret_cast<const char *>(&b164), 4);
    filestream.write(reinterpret_cast<const char *>(&ntitle), 4);
    filestream.write(title, 160);
    filestream.write(reinterpret_cast<const char *>(&b164), 4);

    const int32_t b4 = 4;
    filestream.write(reinterpret_cast<const char *>(&b4), 4);
    filestream.write(reinterpret_cast<const char *>(&natoms), 4);
    filestream.write(reinterpret_cast<const char *>(&b4), 4);
}

inline auto TrajWriter::DCDFrame(const OpenMM::State &state) -> void {
    if (pbc) {
        Vec3 a, b, c;
        state.getPeriodicBoxVectors(a, b, c);

        const double la_nm = std::sqrt(a.dot(a));
        const double lb_nm = std::sqrt(b.dot(b));
        const double lc_nm = std::sqrt(c.dot(c));
        const double la = la_nm * unit::NANOMETER2ANGSTROM;
        const double lb = lb_nm * unit::NANOMETER2ANGSTROM;
        const double lc = lc_nm * unit::NANOMETER2ANGSTROM;

        // 余弦用 nm 矢量, 避免边长已换成 Angstrom 后点积单位不一致.
        const double cos_alpha =
            (lb_nm * lc_nm > 0) ? (b.dot(c) / (lb_nm * lc_nm)) : 0.0;
        const double cos_beta =
            (la_nm * lc_nm > 0) ? (a.dot(c) / (la_nm * lc_nm)) : 0.0;
        const double cos_gamma =
            (la_nm * lb_nm > 0) ? (a.dot(b) / (la_nm * lb_nm)) : 0.0;

        const double unitcell[6] = {la, cos_gamma, lb, cos_beta, cos_alpha, lc};

        const int32_t b48 = 48;
        filestream.write(reinterpret_cast<const char *>(&b48), 4);
        filestream.write(reinterpret_cast<const char *>(unitcell), 48);
        filestream.write(reinterpret_cast<const char *>(&b48), 4);
    }

    const std::vector<Vec3> &positions = state.getPositions();
    for (int i = 0; i < natoms; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        dcdx[idx] =
            static_cast<float>(positions[idx][0] * unit::NANOMETER2ANGSTROM);
        dcdy[idx] =
            static_cast<float>(positions[idx][1] * unit::NANOMETER2ANGSTROM);
        dcdz[idx] =
            static_cast<float>(positions[idx][2] * unit::NANOMETER2ANGSTROM);
    }

    auto write_rec = [this](const float *data) {
        const int32_t b = natoms * 4;
        filestream.write(reinterpret_cast<const char *>(&b), 4);
        filestream.write(reinterpret_cast<const char *>(data), b);
        filestream.write(reinterpret_cast<const char *>(&b), 4);
    };

    write_rec(dcdx.data());
    write_rec(dcdy.data());
    write_rec(dcdz.data());

    ++frame_count;
    const auto current_pos = filestream.tellp();
    filestream.seekp(8);
    filestream.write(reinterpret_cast<const char *>(&frame_count), 4);
    filestream.seekp(current_pos);
}
} // namespace traj
