#pragma once

#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli-main.h"
#include "inp.h"

#include <openmm/Context.h>
#include <openmm/Integrator.h>
#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/State.h>
#include <openmm/System.h>
#include <openmm/serialization/XmlSerializer.h>

#ifdef OPENMM_HAS_AMOEBA
extern "C" void registerAmoebaSerializationProxies();
#endif

template <typename T>
inline auto LoadXml(const std::string &path) -> std::unique_ptr<T> {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("ERROR: XML file not opened: " + path);
    }
    return std::unique_ptr<T>(OpenMM::XmlSerializer::deserialize<T>(input));
}

inline auto SetupPlatform(const std::string &name, int threads, int cuda_device)
    -> OpenMM::Platform & {
    auto &platform = OpenMM::Platform::getPlatformByName(name);
    if (name == "CPU" && threads > 0) {
        platform.setPropertyDefaultValue("Threads", std::to_string(threads));
    }
    if (name == "CUDA" && cuda_device >= 0) {
        platform.setPropertyDefaultValue("CudaDeviceIndex",
                                         std::to_string(cuda_device));
    }
    return platform;
}

struct PreparedContext {
    std::unique_ptr<OpenMM::System> system;
    std::unique_ptr<OpenMM::Integrator> integrator;
    std::unique_ptr<OpenMM::Context> context;
};

struct PreparedSystems {
    PreparedContext full;
    PreparedContext solute;
    std::vector<int> solute_to_full;
    std::vector<std::pair<int, int>> solute_regions;
};

inline void ApplyFullState(OpenMM::Context &context,
                           const OpenMM::State &state) {
    context.setState(state);
    if (context.getSystem().usesPeriodicBoundaryConditions()) {
        OpenMM::Vec3 a, b, c;
        state.getPeriodicBoxVectors(a, b, c);
        context.setPeriodicBoxVectors(a, b, c);
    }
}

inline void ApplySoluteState(OpenMM::Context &context,
                             const OpenMM::State &full_state,
                             const std::vector<int> &solute_to_full) {
    const auto &full_positions = full_state.getPositions();
    std::vector<OpenMM::Vec3> positions;
    positions.reserve(solute_to_full.size());
    for (const int atom : solute_to_full) {
        positions.push_back(full_positions[atom]);
    }
    context.setPositions(positions);
    context.setTime(full_state.getTime());

    try {
        const auto &full_velocities = full_state.getVelocities();
        std::vector<OpenMM::Vec3> velocities;
        velocities.reserve(solute_to_full.size());
        for (const int atom : solute_to_full) {
            velocities.push_back(full_velocities[atom]);
        }
        context.setVelocities(velocities);
    } catch (const OpenMM::OpenMMException &) {}

    if (context.getSystem().usesPeriodicBoundaryConditions()) {
        OpenMM::Vec3 a, b, c;
        full_state.getPeriodicBoxVectors(a, b, c);
        context.setPeriodicBoxVectors(a, b, c);
    }
}

inline auto PrepareSystems(const CliOptions &opt, const InpOptions &inp)
    -> PreparedSystems {
    OpenMM::Platform::loadPluginsFromDirectory(
        OpenMM::Platform::getDefaultPluginsDirectory());
#ifdef OPENMM_HAS_AMOEBA
    registerAmoebaSerializationProxies();
#endif

    PreparedSystems prepared;
    prepared.full.system = LoadXml<OpenMM::System>(opt.system_files[0]);
    prepared.solute.system = LoadXml<OpenMM::System>(opt.system_files[1]);
    prepared.full.integrator = LoadXml<OpenMM::Integrator>(opt.integrator_file);
    prepared.solute.integrator =
        LoadXml<OpenMM::Integrator>(opt.integrator_file);

    const auto full_state = LoadXml<OpenMM::State>(opt.state_file);
    const int full_atoms = prepared.full.system->getNumParticles();
    const int solute_atoms = prepared.solute.system->getNumParticles();
    if (static_cast<int>(full_state->getPositions().size()) != full_atoms) {
        throw std::runtime_error(
            "ERROR: full State and System have different particle counts");
    }

    auto selection = ParseAtomRegions(inp, full_atoms, solute_atoms);
    prepared.solute_to_full = std::move(selection.solute_to_full);
    prepared.solute_regions = std::move(selection.solute_regions);

    auto &full_platform = SetupPlatform(opt.platform_names[0], opt.threads[0],
                                        opt.cuda_device[0]);
    auto &solute_platform = SetupPlatform(opt.platform_names[1], opt.threads[1],
                                          opt.cuda_device[1]);
    prepared.full.context = std::make_unique<OpenMM::Context>(
        *prepared.full.system, *prepared.full.integrator, full_platform);
    prepared.solute.context = std::make_unique<OpenMM::Context>(
        *prepared.solute.system, *prepared.solute.integrator, solute_platform);

    ApplyFullState(*prepared.full.context, *full_state);
    ApplySoluteState(*prepared.solute.context, *full_state,
                     prepared.solute_to_full);
    return prepared;
}

inline void PrintPreparedSystem(const std::string &label,
                                const PreparedContext &prepared) {
    std::cout << label << ": " << prepared.system->getNumParticles()
              << " particles, " << prepared.system->getNumForces()
              << " forces, platform "
              << prepared.context->getPlatform().getName() << ", periodic "
              << (prepared.system->usesPeriodicBoundaryConditions() ? "yes"
                                                                    : "no")
              << '\n';
}
