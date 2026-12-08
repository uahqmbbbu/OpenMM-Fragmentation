#pragma once

// main 各入口共用的流程：读入体系、建溶质 Context、分块、添加 Modify Force，
// 再按 --sp/--frames/--md 运行。入口只决定分块方式（核酸 / 蛋白）与外层力场：
//   Amber：ModMM 扣除溶质，ModNonbonded 在片段间原子对上补回长程项
//   AMOEBA：ModAmoeba 同时负责溶质扣除与片段间长程项

#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

#include "fragment/basic.h"
#include "inp.h"
#include "main-cli.h"
#include "main-setup.h"
#include "md/frames.h"
#include "md/md.h"
#include "system-prepare.h"

extern "C" void registerReferenceModifyKernelFactories();
#ifdef OPENMM_HAS_CUDA
#include "platforms/cuda/CudaModifyLoader.h"
#endif

namespace main_run {

enum class ForceField : std::uint8_t { Amber, Amoeba };

// 由溶质 System 与 regions（溶质内 0-based 闭区间）构造分块
using MakeFragment = std::function<std::unique_ptr<Fragment>(
    const OpenMM::System &, const std::vector<std::pair<int, int>> &)>;

namespace detail {
inline auto Run(const CliOptions &opt, ForceField force_field,
                const MakeFragment &make_fragment) -> int {
    const bool amoeba = force_field == ForceField::Amoeba;
    main_setup::CheckLongRangeOption(opt, amoeba);
    md::FramesOptions frames;
    if (!opt.frames_file.empty()) {
        frames = main_setup::BuildFramesOptions(opt);
    }
    const auto inp = ParseInpFile(opt.input_file);
    auto prepared = PrepareSystems(opt, inp);
    auto solute = std::move(prepared.solute);
    auto full = std::move(prepared.full);
    auto full_state = std::move(prepared.full_state);

    auto solute_context = main_setup::CreateSoluteContext(
        solute, opt, *full_state, prepared.solute_to_full);

    const auto solute_atomic_numbers =
        main_setup::GetAtomicNumbers(*solute.system);
    const auto full_atomic_numbers = main_setup::GetAtomicNumbers(*full.system);

    const auto fragment = make_fragment(*solute.system, prepared.solute_regions);
    fragment->Initialize();
    std::cout << fragment->Name() << ": " << fragment->frags.size()
              << " fragments, " << fragment->nb_i.size()
              << " inter-fragment pairs" << std::endl;

    registerReferenceModifyKernelFactories();
#ifdef OPENMM_HAS_CUDA
    if (opt.platform_names[0] == "CUDA") { RegisterCudaModifyKernels(); }
#endif
    if (amoeba) {
        // ModAmoeba 同时计算溶质扣除与片段间长程项，参数都取自溶质 Context
        main_setup::AddModAmoeba(*full.system, solute_context,
                                 prepared.solute_to_full, *fragment,
                                 !opt.no_long_range);
    } else {
        main_setup::AddModMM(*full.system, solute_context,
                             prepared.solute_to_full);
        if (!opt.no_long_range) {
            auto long_range_system =
                LoadXml<OpenMM::System>(opt.solute_system);
            main_setup::AddLongRangeForce(*full.system,
                                          std::move(long_range_system),
                                          prepared.solute_to_full, *fragment);
        }
    }
    if (!opt.no_mlp) {
        main_setup::AddModMLP(
            *full.system,
            main_setup::CreateMLPChannel(*solute.system, inp, *fragment,
                                         solute_atomic_numbers),
            prepared.solute_to_full);
    }

    // 多帧单点按 force group 拆分能量；group 须在建 Context 前设好
    std::vector<md::EnergyGroup> energy_groups;
    if (!opt.frames_file.empty()) {
        energy_groups = main_setup::AssignEnergyGroups(*full.system);
    }

    main_setup::CreateFullContext(full, opt, *full_state);
    const auto run = main_setup::BuildRunOptions(opt, inp, *full.system);
    if (!opt.frames_file.empty()) {
        md::SinglePointFrames(*full.context, energy_groups, frames);
    } else if (opt.sp) {
        md::SinglePoint(*full.context, run, full_atomic_numbers);
    } else {
        md::Dynamics(full.integrator.get(), *full.context, run,
                     full_atomic_numbers);
    }
    return 0;
}
} // namespace detail

// 出错时正常返回而不是终止进程：析构 Context 与 System 时 shm 通道被标记为
// 关闭并删除，client 随之退出，也不会留下旧通道给下次运行的 client 接入
inline auto Run(const CliOptions &opt, ForceField force_field,
                const MakeFragment &make_fragment) -> int {
    try {
        return detail::Run(opt, force_field, make_fragment);
    } catch (const std::exception &error) {
        std::cerr << "ERROR: " << error.what() << std::endl;
        return 1;
    }
}

} // namespace main_run
