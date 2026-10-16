#pragma once
// 轨迹写出: xyz / extxyz / dcd. 坐标由 OpenMM 的 nm 转为 Angstrom,
// extxyz 额外带力 (kJ/mol/nm -> eV/Angstrom).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "topology/element.h"

#include <openmm/State.h>

namespace traj {
enum class Format : std::uint8_t { XYZ, ExtXYZ, DCD };

class TrajWriter {
  public:
    TrajWriter(const std::string &filename, Format traj_format,
               const std::vector<int> &types_in, bool pbc_condition);

    auto WriteFrame(const OpenMM::State &state, int step) -> void;

  private:
    std::string trajname;
    std::ofstream filestream;
    Format format;

    int32_t natoms;
    int32_t frame_count = 0;

    std::vector<int> types;
    std::vector<std::string> elements;
    auto Type2Element() -> void;

    bool pbc = false;
    auto SetUnitCell(bool enable) -> void;

    auto XYZ(const OpenMM::State &state, int step) -> void;
    auto ExtXYZ(const OpenMM::State &state, int step) -> void;

    std::vector<float> dcdx, dcdy, dcdz;
    auto DCDHead() -> void;
    auto DCDFrame(const OpenMM::State &state) -> void;
};

inline TrajWriter::TrajWriter(const std::string &filename,
                              const Format traj_format,
                              const std::vector<int> &types_in,
                              const bool pbc_condition)
    : trajname(filename), format(traj_format), types(types_in),
      pbc(pbc_condition) {
    natoms = static_cast<int32_t>(types.size());
    if (format == Format::DCD) {
        filestream.open(filename, std::ios::binary);
        if (!filestream) {
            throw std::runtime_error("ERROR: trajectory not opened: " +
                                     filename);
        }
        DCDHead();
        SetUnitCell(pbc_condition);
        dcdx.resize(static_cast<std::size_t>(natoms));
        dcdy.resize(static_cast<std::size_t>(natoms));
        dcdz.resize(static_cast<std::size_t>(natoms));
    } else {
        filestream.open(filename);
        if (!filestream) {
            throw std::runtime_error("ERROR: trajectory not opened: " +
                                     filename);
        }
        Type2Element();
    }
}

inline auto TrajWriter::Type2Element() -> void {
    elements.reserve(types.size());
    for (const auto t : types) {
        const std::string symbol = ElementFromAtomicNumber(t);
        elements.push_back(symbol.empty() ? "X" : symbol);
    }
}

inline auto TrajWriter::SetUnitCell(bool enable) -> void {
    pbc = enable;
    if (format == Format::DCD && filestream.is_open()) {
        const auto current_pos = filestream.tellp();
        // DCD header: 4 (记录长度 84) + 4 ("CORD") + 10 个 int32 = 48,
        // 第 11 个控制整数是 CHARMM 的晶胞标志.
        filestream.seekp(48);
        const int32_t flag = enable ? 1 : 0;
        filestream.write(reinterpret_cast<const char *>(&flag), 4);
        filestream.seekp(current_pos);
    }
}

inline auto TrajWriter::WriteFrame(const OpenMM::State &state, const int step)
    -> void {
    if (format == Format::DCD) {
        DCDFrame(state);
    } else if (format == Format::XYZ) {
        XYZ(state, step);
    } else if (format == Format::ExtXYZ) {
        ExtXYZ(state, step);
    }
}

} // namespace traj

#include "traj_write.h"
