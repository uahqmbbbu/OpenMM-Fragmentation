#pragma once
// 单点与动力学循环. 从 frag-method-on-OpenMM/md 的 md.h 搬来,
// 配置不再走 INI: 轨迹路径/格式、步数、间隔、最小化、restart 由调用方填
// RunOptions. 力组与旧入口一致, 供单点分项能量:
//   1 MLP, 2 bond/angle/dihedral, 3 nonbonded, 4 CMMotionRemover.

#include "md/reporter.h"
#include "md/traj.h"
#include "unit.h"
#include "util.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <openmm/Context.h>
#include <openmm/Force.h>
#include <openmm/Integrator.h>
#include <openmm/LocalEnergyMinimizer.h>
#include <openmm/State.h>
#include <openmm/System.h>

namespace md {

struct RunOptions {
    int steps{0};
    int interval{1};
    bool minimize{false};
    std::string traj;
    traj::Format format{traj::Format::ExtXYZ};
    bool pbc{false};
    std::string restart{"restart.xml"};
    double minimize_tolerance{10.0}; // kJ/mol/nm, OpenMM 默认
    int minimize_max_iterations{0};  // 0 表示不限制, OpenMM 默认
};

inline auto FormatFromTraj(const std::string &path) -> traj::Format {
    const std::string ext = ToLower(path_util::Extension(path));
    if (ext == ".dcd") { return traj::Format::DCD; }
    if (ext == ".extxyz") { return traj::Format::ExtXYZ; }
    if (ext == ".xyz") { return traj::Format::XYZ; }
    throw std::runtime_error(
        "ERROR: trajectory format must be .dcd, .xyz or .extxyz: " + path);
}

inline auto SystemMass(const OpenMM::System &system) -> double {
    double mass = 0.0;
    for (int i = 0; i < system.getNumParticles(); ++i) {
        mass += system.getParticleMass(i);
    }
    return mass;
}

inline auto SetForceGroupIfPresent(OpenMM::System &system,
                                   const std::string &name, int group) -> void {
    for (int i = 0; i < system.getNumForces(); ++i) {
        OpenMM::Force &force = system.getForce(i);
        if (force.getName() == name) {
            force.setForceGroup(group);
            return;
        }
    }
}

// mlp 单独传入: addForce 之后它还没有名字可查
inline auto AssignForceGroups(OpenMM::System &system, OpenMM::Force &mlp)
    -> void {
    mlp.setForceGroup(1);
    SetForceGroupIfPresent(system, "HarmonicBondForce", 2);
    SetForceGroupIfPresent(system, "HarmonicAngleForce", 2);
    SetForceGroupIfPresent(system, "PeriodicTorsionForce", 2);
    SetForceGroupIfPresent(system, "NonbondedForce", 3);
    SetForceGroupIfPresent(system, "CMMotionRemover", 4);
}

inline auto SinglePoint(OpenMM::Context &context, const RunOptions &opt,
                        const std::vector<int> &types) -> void {
    std::cout << "\n"
              << "-------       OpenMM Single Point       -------\n"
              << std::flush;

    traj::TrajWriter traj(opt.traj, opt.format, types, opt.pbc);

    std::cout << std::fixed << std::setprecision(7);
    std::cout << "MLP Energy: "
              << context.getState(OpenMM::State::Energy, false, 1 << 1)
                         .getPotentialEnergy() /
                     unit::HATREE2KJ
              << " Eh" << std::endl;
    std::cout << "Bond/Angle/Dihedral Energy: "
              << context.getState(OpenMM::State::Energy, false, 1 << 2)
                         .getPotentialEnergy() /
                     unit::HATREE2KJ
              << " Eh" << std::endl;
    std::cout << "Nonbonded Energy: "
              << context.getState(OpenMM::State::Energy, false, 1 << 3)
                         .getPotentialEnergy() /
                     unit::HATREE2KJ
              << " Eh" << std::endl;
    std::cout << "CMMotionRemover Energy: "
              << context.getState(OpenMM::State::Energy, false, 1 << 4)
                         .getPotentialEnergy() /
                     unit::HATREE2KJ
              << " Eh" << std::endl;

    const OpenMM::State state =
        context.getState(OpenMM::State::Energy | OpenMM::State::Positions |
                             OpenMM::State::Forces,
                         opt.pbc);
    const OpenMM::System &system = context.getSystem();
    std::cout << reporter::Log(state, system, 1, 0.0, SystemMass(system));
    traj.WriteFrame(state, 1);
    std::cout << std::endl;
}

inline auto Dynamics(OpenMM::Integrator *integrator, OpenMM::Context &context,
                     const RunOptions &opt, const std::vector<int> &types)
    -> void {

    if (opt.steps <= 0) {
        throw std::runtime_error("ERROR: md requires steps > 0 in inp file");
    }
    if (opt.interval <= 0) {
        throw std::runtime_error("ERROR: interval must be positive");
    }

    std::cout << "\n"
              << "-------     OpenMM Molecular Dynamics     -------\n"
              << std::flush;

    traj::TrajWriter traj(opt.traj, opt.format, types, opt.pbc);

    if (opt.minimize) {
        std::cout << "Minimizing..." << std::endl;
        OpenMM::LocalEnergyMinimizer::minimize(context, opt.minimize_tolerance,
                                               opt.minimize_max_iterations);
        std::cout << "Minimize Success." << std::endl;
    }

    std::cout << "Running Dynamics" << std::endl;
    for (int i = 0; i < opt.steps; i += opt.interval) {
        const int nstep = std::min(opt.interval, opt.steps - i);
        const auto begin = std::chrono::high_resolution_clock::now();
        integrator->step(nstep);
        const auto end = std::chrono::high_resolution_clock::now();
        const double seconds =
            std::chrono::duration<double>(end - begin).count();

        const OpenMM::State state = context.getState(
            OpenMM::State::Energy | OpenMM::State::Positions |
                OpenMM::State::Velocities | OpenMM::State::Forces |
                OpenMM::State::Parameters,
            opt.pbc);
        const OpenMM::System &system = context.getSystem();

        const int step = i + nstep;
        traj.WriteFrame(state, step);
        reporter::Restart(&state, opt.restart);
        std::cout << reporter::Log(state, system, step, seconds,
                                   SystemMass(system));
        std::cout << std::endl;
    }
}

} // namespace md
