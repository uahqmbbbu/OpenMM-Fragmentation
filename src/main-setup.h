#pragma once

#include <array>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ModAmoeba.h"
#include "ModMLP.h"
#include "ModMM.h"
#include "ModNonbonded.h"

#include "element.h"
#include "fragment/basic.h"
#include "fragment/serialize.h"
#include "inp.h"
#include "ipc/shm_channel.h"
#include "main-cli.h"
#include "md/frames.h"
#include "md/md.h"
#include "system-prepare.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/NonbondedForce.h>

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
    PrintPreparedSystem("Solute", solute);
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
                             const Fragment &fragment,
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
                              const Fragment &fragment) {
    const bool has_nonbonded =
        detail::HasForce<OpenMM::NonbondedForce>(*long_range_system);
    if (!has_nonbonded) {
        throw std::runtime_error(
            "ERROR: --solute-system has no NonbondedForce; AMOEBA systems "
            "require the -amoeba entry");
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
                         const Fragment &fragment, bool long_range) {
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

// Amber 入口的长程项取自 --solute-system；AMOEBA 入口的长程项取自溶质
// System（-s 的第二个 XML），不接受 --solute-system
inline void CheckLongRangeOption(const CliOptions &opt, bool amoeba) {
    if (amoeba && !opt.solute_system.empty()) {
        throw std::runtime_error(
            "ERROR: AMOEBA entries take long-range parameters from the solute "
            "System (second -s file); drop --solute-system");
    }
    if (!amoeba && !opt.no_long_range && opt.solute_system.empty()) {
        throw std::runtime_error(
            "ERROR: --solute-system is required for the ModNonbonded "
            "long-range correction; pass --no-long-range to disable it");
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

// 多帧单点用：给每个 Modify Force 分配独立的 force group，取标准力没用到的
// 最小编号；标准力保持原 group。NonbondedForce 的倒易空间部分可以单独指定
// group，同样算作标准力占用。须在建 full Context 之前调用
inline auto AssignEnergyGroups(OpenMM::System &system)
    -> std::vector<md::EnergyGroup> {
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

    std::vector<md::EnergyGroup> groups;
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
        {"--residue-info", opt.residue_info},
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

// 多帧单点的帧列表与输出路径；在建 Context 之前调用，路径有误时尽早报错
inline auto BuildFramesOptions(const CliOptions &opt) -> md::FramesOptions {
    md::FramesOptions frames;
    frames.frames = md::ReadFrameList(opt.frames_file);
    CheckFrameOutputs(opt, frames.frames);
    frames.energies_file = opt.energies_file;
    frames.forces_file = opt.forces_file;
    return frames;
}

} // namespace main_setup
