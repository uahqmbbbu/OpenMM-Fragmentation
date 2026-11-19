#pragma once

#include <iostream>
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
    run.format = md::FormatFromTraj(opt.traj_file);
    run.pbc = full_system.usesPeriodicBoundaryConditions();
    run.restart = opt.restart_file;
    return run;
}

} // namespace main_setup
