#pragma once

// 多帧单点：与 md.h 的单点、动力学并列的运行模式。同一 Context 逐帧应用
// State，按 force group 分别输出能量（与可选的力）

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "system-prepare.h"
#include "unit.h"

#include <openmm/Context.h>
#include <openmm/State.h>
#include <openmm/System.h>

namespace md {

// 单独计算能量的一个 force group，label 为表头中的列名
struct EnergyGroup {
    std::string label;
    int group;
};

struct FramesOptions {
    std::vector<std::string> frames; // 各帧的 State XML
    std::string energies_file;
    // 为空则不输出力
    std::string forces_file;
};

// 帧列表：每行一个 State XML，忽略空行与 # 开头的行
inline auto ReadFrameList(const std::string &path) -> std::vector<std::string> {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("ERROR: frame list not opened: " + path);
    }
    std::vector<std::string> frames;
    std::string line;
    while (std::getline(input, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') { continue; }
        const auto last = line.find_last_not_of(" \t\r");
        frames.push_back(line.substr(first, last - first + 1));
    }
    if (frames.empty()) {
        throw std::runtime_error("ERROR: frame list is empty: " + path);
    }
    return frames;
}

// 多帧单点：Context 只建一次，逐帧按单帧 --sp 的方式应用 State 后，按 force
// group 分别取能量。每行输出：帧名、总 Ep、标准力（其余所有 group）、各
// Modify Force，单位 Eh。opt.forces_file 非空时，每帧在其后追加一条记录：按
// standard、各 Modify Force 的顺序，每部分为全部粒子的力 [num_atoms][3]，
// float64（本机字节序），单位 Eh/Angstrom；记录顺序与能量表的行一致，
// 一帧的各部分全部算完后才整条写入
inline void SinglePointFrames(OpenMM::Context &context,
                              const std::vector<EnergyGroup> &groups,
                              const FramesOptions &opt) {
    std::cout << "\n"
              << "-------   OpenMM Multi-Frame Single Point   -------\n"
              << std::flush;

    const auto &energies_file = opt.energies_file;
    const auto &forces_file = opt.forces_file;
    const auto &frames = opt.frames;
    const bool with_forces = !forces_file.empty();
    std::ofstream out(energies_file);
    if (!out) {
        throw std::runtime_error("ERROR: energy file not opened: " +
                                 energies_file);
    }
    std::ofstream force_out;
    if (with_forces) {
        force_out.open(forces_file, std::ios::binary);
        if (!force_out) {
            throw std::runtime_error("ERROR: force file not opened: " +
                                     forces_file);
        }
    }

    int mod_mask = 0;
    for (const auto &g : groups) { mod_mask |= 1 << g.group; }
    const int standard_mask = ~mod_mask;

    const auto &system = context.getSystem();
    const int num_atoms = system.getNumParticles();

    out << "# frame Ep standard";
    for (const auto &g : groups) { out << ' ' << g.label; }
    out << "   (Eh; standard = all force groups except";
    for (const auto &g : groups) { out << ' ' << g.group; }
    out << ")\n";
    if (with_forces) {
        out << "# forces " << forces_file << ": per frame float64 ["
            << groups.size() + 1 << "][" << num_atoms
            << "][3] Eh/Angstrom, parts in the column order above\n";
    }

    const auto check_written = [&out, &energies_file, &force_out,
                                &forces_file, with_forces] {
        if (!out) {
            throw std::runtime_error("ERROR: failed writing energy file: " +
                                     energies_file);
        }
        if (with_forces && !force_out) {
            throw std::runtime_error("ERROR: failed writing force file: " +
                                     forces_file);
        }
    };

    // 帧 State 没有的参数统一取初始 --state 的值，不沿用上一帧的
    const std::map<std::string, double> base_parameters =
        context.getParameters();
    // kJ/mol/nm -> Eh/Angstrom
    const double force_scale = unit::ANGSTROM2NANOMETER / unit::HATREE2KJ;
    // 一帧的力记录：[standard, 各 Modify Force][num_atoms][3]
    const std::size_t part_size = static_cast<std::size_t>(num_atoms) * 3;
    std::vector<double> frame_forces;
    if (with_forces) { frame_forces.resize(part_size * (groups.size() + 1)); }
    const auto energy_of = [&context, with_forces, force_scale, part_size,
                            &frame_forces](int mask, std::size_t part) {
        const int types = with_forces
                              ? (OpenMM::State::Energy | OpenMM::State::Forces)
                              : OpenMM::State::Energy;
        const auto state = context.getState(types, false, mask);
        if (with_forces) {
            const auto &forces = state.getForces();
            double *dst = frame_forces.data() + part * part_size;
            for (std::size_t i = 0; i < forces.size(); ++i) {
                for (int d = 0; d < 3; ++d) {
                    dst[3 * i + d] = forces[i][d] * force_scale;
                }
            }
        }
        return state.getPotentialEnergy() / unit::HATREE2KJ;
    };

    const int total = static_cast<int>(frames.size());
    for (int k = 0; k < total; ++k) {
        const auto &path = frames[k];
        const auto begin = std::chrono::high_resolution_clock::now();
        const auto state = LoadXml<OpenMM::State>(path);
        if (static_cast<int>(state->getPositions().size()) != num_atoms) {
            throw std::runtime_error(
                "ERROR: frame State and full System have different particle "
                "counts: " +
                path);
        }
        for (const auto &[name, value] : base_parameters) {
            context.setParameter(name, value);
        }
        // 与单帧 --sp 相同：setState 只应用 State 中有的数据（如只有坐标时
        // 速度保持不变），周期体系再设一次盒子
        ApplyFullState(context, *state);

        const double standard = energy_of(standard_mask, 0);
        std::vector<double> parts;
        parts.reserve(groups.size());
        double ep = standard;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            parts.push_back(energy_of(1 << groups[i].group, i + 1));
            ep += parts.back();
        }
        const double seconds =
            std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - begin)
                .count();

        const auto name = std::filesystem::path(path).stem().string();
        char buffer[64];
        out << name;
        std::snprintf(buffer, sizeof(buffer), " %.10f %.10f", ep, standard);
        out << buffer;
        for (const double e : parts) {
            std::snprintf(buffer, sizeof(buffer), " %.10f", e);
            out << buffer;
        }
        out << '\n' << std::flush;
        if (with_forces) {
            force_out.write(
                reinterpret_cast<const char *>(frame_forces.data()),
                static_cast<std::streamsize>(frame_forces.size() *
                                             sizeof(double)));
            force_out.flush();
        }
        check_written();

        std::snprintf(buffer, sizeof(buffer), "%.7f Eh  %.2f s", ep, seconds);
        std::cout << "Frame " << (k + 1) << '/' << total << ' ' << name
                  << "  Ep " << buffer << '\n'
                  << std::flush;
    }
    out.close();
    if (with_forces) { force_out.close(); }
    check_written();
    std::cout << std::endl;
}

} // namespace md
