#pragma once

#include "md/reporter.h"
#include "md/traj.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <openmm/Context.h>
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
    double minimize_tolerance{10.0};
    int minimize_max_iterations{0};
};

inline auto FormatFromTraj(const std::string &path) -> traj::Format {
    std::string ext = std::filesystem::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });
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

inline auto SinglePoint(OpenMM::Context &context, const RunOptions &opt,
                        const std::vector<int> &types) -> void {
    std::cout << "\n"
              << "-------       OpenMM Single Point       -------\n"
              << std::flush;

    traj::TrajWriter traj(opt.traj, opt.format, types, opt.pbc);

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
