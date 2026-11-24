#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ModAmoeba.h"
#include "ModMLP.h"
#include "ModMM.h"
#include "ModNonbonded.h"

#include "element.h"
#include "fragment/nucleic.h"
#include "fragment/serialize.h"
#include "inp.h"
#include "ipc/shm_channel.h"
#include "main-nucleic-cli.h"
#include "md/md.h"
#include "system-prepare.h"
#include "unit.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/NonbondedForce.h>
#include <openmm/serialization/XmlSerializer.h>

namespace main_setup {

namespace detail {
template <typename ForceType>
auto HasForce(const OpenMM::System &system) -> bool {
    for (int i = 0; i < system.getNumForces(); ++i) {
        if (dynamic_cast<const ForceType *>(&system.getForce(i)) != nullptr) {
            return true;
        }
    }
    return false;
}
} // namespace detail

inline auto CreateSoluteContext(PreparedContext &solute, const CliOptions &opt,
                                const OpenMM::State &full_state,
                                const std::vector<int> &solute_to_full)
    -> std::shared_ptr<OpenMM::Context> {
    auto &platform = SetupPlatform(opt.platform_names[1], opt.threads[1],
                                   opt.cuda_device[1]);
    solute.context = std::make_unique<OpenMM::Context>(
        *solute.system, *solute.integrator, platform);
    ApplySoluteState(*solute.context, full_state, solute_to_full);
    PrintPreparedSystem("Nucleic", solute);
    std::cout << "Mapped solute atoms: " << solute_to_full.size() << std::endl;
    return {std::move(solute.context)};
}

inline auto GetAtomicNumbers(const OpenMM::System &system) -> std::vector<int> {
    std::vector<int> atomic_numbers(system.getNumParticles());
    for (int atom = 0; atom < system.getNumParticles(); ++atom) {
        atomic_numbers[atom] =
            AtomicNumberFromMass(system.getParticleMass(atom), atom);
    }
    return atomic_numbers;
}

inline auto CreateMLPChannel(const OpenMM::System &solute_system,
                             const InpOptions &inp,
                             const NucleicFragment &fragment,
                             const std::vector<int> &atomic_numbers)
    -> std::unique_ptr<MLPipc::Channel> {
    const auto frags_blob = frag_ser::Serialize(fragment.frags);
    const std::string shm_name = inp.GetOne("shm", "mlp0");
    return MLPipc::server::Create(
        shm_name, static_cast<MLPipc::u32>(solute_system.getNumParticles()),
        frags_blob, atomic_numbers);
}

inline void AddModMM(OpenMM::System &full_system,
                     const std::shared_ptr<OpenMM::Context> &solute_context,
                     const std::vector<int> &solute_to_full) {
    auto *mod_mm = new Modify::ModMM();
    mod_mm->setSoluteToFull(solute_to_full);
    mod_mm->setSoluteContext(solute_context);
    full_system.addForce(mod_mm);
}

// Amber 入口：扣除项由 ModMM 计算，这里只添加 ModNonbonded 长程项
inline void AddLongRangeForce(OpenMM::System &full_system,
                              std::unique_ptr<OpenMM::System> long_range_system,
                              const std::vector<int> &solute_to_full,
                              const NucleicFragment &fragment) {
    const bool has_nonbonded =
        detail::HasForce<OpenMM::NonbondedForce>(*long_range_system);
    if (!has_nonbonded) {
        throw std::runtime_error(
            "ERROR: --solute-system has no NonbondedForce; AMOEBA long-range "
            "System requires main-nucleic-amoeba");
    }
    // 截断与计算方式取自 long-range System 中的 Force，不再读 inp
    auto *mod_nonbonded = new Modify::ModNonbonded();
    mod_nonbonded->setSoluteToFull(solute_to_full);
    mod_nonbonded->setNonbondedI(fragment.nb_i);
    mod_nonbonded->setNonbondedJ(fragment.nb_j);
    mod_nonbonded->setSoluteSystem(std::move(long_range_system));
    full_system.addForce(mod_nonbonded);
}

// AMOEBA 入口：ModAmoeba 同时负责溶质扣除（溶质 Context）与片段间长程项，
// 不再添加 ModMM。多极矩与 vdW 参数全部取自溶质 Context 的 System（-s 的第二
// 个 XML）。long_range 为 false 时不设原子对，只做扣除
inline void AddModAmoeba(OpenMM::System &full_system,
                         const std::shared_ptr<OpenMM::Context> &solute_context,
                         const std::vector<int> &solute_to_full,
                         const NucleicFragment &fragment, bool long_range) {
    const auto &solute_system = solute_context->getSystem();
    if (!detail::HasForce<OpenMM::AmoebaMultipoleForce>(solute_system) ||
        !detail::HasForce<OpenMM::AmoebaVdwForce>(solute_system)) {
        throw std::runtime_error(
            "ERROR: solute System (second -s file) needs AmoebaMultipoleForce "
            "and AmoebaVdwForce");
    }
    auto *mod_amoeba = new Modify::ModAmoeba();
    mod_amoeba->setSoluteToFull(solute_to_full);
    if (long_range) {
        mod_amoeba->setNonbondedI(fragment.nb_i);
        mod_amoeba->setNonbondedJ(fragment.nb_j);
    }
    mod_amoeba->setSoluteContext(solute_context);
    full_system.addForce(mod_amoeba);
}

// AMOEBA 入口不使用 --solute-system，只为与 Amber 入口共用运行脚本而保留：
// 与 -s 的第二个 System 不一致时告警，不报错
inline void WarnIfSoluteSystemDiffers(const OpenMM::System &solute_system,
                                      const std::string &path) {
    const auto other = LoadXml<OpenMM::System>(path);
    std::stringstream expected;
    std::stringstream actual;
    OpenMM::XmlSerializer::serialize<OpenMM::System>(&solute_system, "System",
                                                     expected);
    OpenMM::XmlSerializer::serialize<OpenMM::System>(other.get(), "System",
                                                     actual);
    if (expected.str() != actual.str()) {
        std::cerr << "WARNING: --solute-system " << path
                  << " differs from the solute System (second -s file); "
                     "main-nucleic-amoeba ignores --solute-system and takes "
                     "all AMOEBA parameters from the solute System"
                  << std::endl;
    }
}

inline void AddModMLP(OpenMM::System &full_system,
                      std::unique_ptr<MLPipc::Channel> channel,
                      const std::vector<int> &solute_to_full) {
    auto *mod_mlp = new Modify::ModMLP();
    mod_mlp->setSoluteToFull(solute_to_full);
    mod_mlp->setChannel(std::move(channel));
    full_system.addForce(mod_mlp);
}

inline void CreateFullContext(PreparedContext &full, const CliOptions &opt,
                              const OpenMM::State &full_state) {
    auto &platform = SetupPlatform(opt.platform_names[0], opt.threads[0],
                                   opt.cuda_device[0]);
    full.context = std::make_unique<OpenMM::Context>(
        *full.system, *full.integrator, platform);
    ApplyFullState(*full.context, full_state);
    PrintPreparedSystem("Full", full);
}

inline auto BuildRunOptions(const CliOptions &opt, const InpOptions &inp,
                            const OpenMM::System &full_system)
    -> md::RunOptions {
    md::RunOptions run;
    run.steps = inp.GetInt("steps", 0);
    run.interval = inp.GetInt("interval", 1);
    run.minimize = inp.GetInt("minimize", 0) != 0;
    run.minimize_tolerance = inp.GetDouble("minimize_tol", 10.0);
    run.minimize_max_iterations = inp.GetInt("minimize_steps", 0);
    run.traj = opt.traj_file;
    // --frames 模式可以不给 -t
    if (!opt.traj_file.empty()) {
        run.format = md::FormatFromTraj(opt.traj_file);
    }
    run.pbc = full_system.usesPeriodicBoundaryConditions();
    run.restart = opt.restart_file;
    return run;
}

struct EnergyGroup {
    std::string label;
    int group;
};

// 多帧单点用：给每个 Modify Force 分配独立的 force group，取标准力没用到的
// 最小编号；标准力保持原 group。NonbondedForce 的倒易空间部分可以单独指定
// group，同样算作标准力占用。须在建 full Context 之前调用
inline auto AssignEnergyGroups(OpenMM::System &system)
    -> std::vector<EnergyGroup> {
    const auto label_of = [](const OpenMM::Force &force) -> std::string {
        if (dynamic_cast<const Modify::ModAmoeba *>(&force) != nullptr) {
            return "ModAmoeba";
        }
        if (dynamic_cast<const Modify::ModMLP *>(&force) != nullptr) {
            return "ModMLP";
        }
        if (dynamic_cast<const Modify::ModMM *>(&force) != nullptr) {
            return "ModMM";
        }
        if (dynamic_cast<const Modify::ModNonbonded *>(&force) != nullptr) {
            return "ModNonbonded";
        }
        return {};
    };

    std::array<bool, 32> used{};
    for (int i = 0; i < system.getNumForces(); ++i) {
        const auto &force = system.getForce(i);
        if (!label_of(force).empty()) { continue; }
        used.at(force.getForceGroup()) = true;
        // 目前的 OpenMM 中只有 NonbondedForce 有单独的倒易空间 group，
        // AMOEBA 的 Force 都没有这个接口；值为 -1 时沿用 force group
        const auto *nonbonded =
            dynamic_cast<const OpenMM::NonbondedForce *>(&force);
        if (nonbonded != nullptr &&
            nonbonded->getReciprocalSpaceForceGroup() >= 0) {
            used.at(nonbonded->getReciprocalSpaceForceGroup()) = true;
        }
    }

    std::vector<EnergyGroup> groups;
    int next = 0;
    for (int i = 0; i < system.getNumForces(); ++i) {
        auto &force = system.getForce(i);
        auto label = label_of(force);
        if (label.empty()) { continue; }
        while (next < 32 && used.at(next)) { ++next; }
        if (next >= 32) {
            throw std::runtime_error("ERROR: no free force group for " + label);
        }
        force.setForceGroup(next);
        used.at(next) = true;
        groups.push_back({std::move(label), next});
    }
    return groups;
}

// 两个路径是否指向同一文件：先转绝对路径再规范化比较（文件不存在时
// weakly_canonical 对相对路径可能原样返回），两者都存在时再按文件身份比较，
// 以识别硬链接
inline auto SameFile(const std::string &a, const std::string &b) -> bool {
    namespace fs = std::filesystem;
    if (a.empty() || b.empty()) { return false; }
    if (fs::weakly_canonical(fs::absolute(a)) ==
        fs::weakly_canonical(fs::absolute(b))) {
        return true;
    }
    std::error_code ec;
    const bool same = fs::equivalent(a, b, ec);
    return !ec && same;
}

// 多帧单点的输出（-e/-f）若指向任何输入文件，打开时会把输入截断；
// 两个输出指向同一文件时会互相覆盖
inline void CheckFrameOutputs(const CliOptions &opt,
                              const std::vector<std::string> &frames) {
    std::vector<std::pair<std::string, std::string>> inputs{
        {"-i", opt.input_file},
        {"--system", opt.system_files[0]},
        {"--system", opt.system_files[1]},
        {"--solute-system", opt.solute_system},
        {"--state", opt.state_file},
        {"--integrator", opt.integrator_file},
        {"--frames", opt.frames_file},
    };
    for (const auto &frame : frames) { inputs.emplace_back("frame", frame); }

    std::vector<std::pair<std::string, std::string>> outputs{
        {"--energies", opt.energies_file}};
    if (!opt.forces_file.empty()) {
        outputs.emplace_back("--forces", opt.forces_file);
    }
    for (const auto &[option, output] : outputs) {
        for (const auto &[source, input] : inputs) {
            if (SameFile(output, input)) {
                throw std::runtime_error("ERROR: " + option + " " + output +
                                         " points to an input file (" +
                                         source + " " + input + ")");
            }
        }
    }
    if (SameFile(opt.energies_file, opt.forces_file)) {
        throw std::runtime_error(
            "ERROR: --forces and --energies point to the same file: " +
            opt.forces_file);
    }
}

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
// Modify Force，单位 Eh。forces_file 非空时，每帧在其后追加一条记录：按
// standard、各 Modify Force 的顺序，每部分为全部粒子的力 [num_atoms][3]，
// float64（本机字节序），单位 Eh/Angstrom；记录顺序与能量表的行一致，
// 一帧的各部分全部算完后才整条写入
inline void SinglePointFrames(OpenMM::Context &context,
                              const std::vector<EnergyGroup> &groups,
                              const CliOptions &opt) {
    std::cout << "\n"
              << "-------   OpenMM Multi-Frame Single Point   -------\n"
              << std::flush;

    const auto &energies_file = opt.energies_file;
    const auto &forces_file = opt.forces_file;
    const auto frames = ReadFrameList(opt.frames_file);
    CheckFrameOutputs(opt, frames);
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

} // namespace main_setup
