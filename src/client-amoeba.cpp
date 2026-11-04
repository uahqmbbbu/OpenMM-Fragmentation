#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "CLI11.hpp"
#include "inp.h"
#include "ipc/shm_channel.h"
#include "system-prepare.h"

#include <openmm/VerletIntegrator.h>

extern "C" void registerAmoebaSerializationProxies();

auto main(int argc, char *argv[]) -> int {
    std::string input_file;
    std::string system_file;
    std::string integrator_file;
    std::string platform_name{"Reference"};
    int threads{4};
    int cuda_device{-1};

    CLI::App app{"AMOEBA client: calculate energy and forces with OpenMM"};
    app.add_option("-i,--input", input_file,
                   "inp file, the same one passed to main-nucleic")
        ->required();
    app.add_option("-s,--system", system_file, "Solute AMOEBA System XML file")
        ->required();
    app.add_option("--integrator", integrator_file,
                   "Integrator XML file; a zero-timestep Verlet integrator is "
                   "used if omitted");
    app.add_option("-p,--platform", platform_name, "OpenMM platform")
        ->capture_default_str();
    app.add_option("-j,--threads", threads, "CPU thread count")
        ->capture_default_str();
    app.add_option("--cuda", cuda_device, "CUDA device index")
        ->capture_default_str();
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError &e) { return app.exit(e); }

    const InpOptions inp = ParseInpFile(input_file);
    const std::string channel_name = inp.GetOne("shm", "mlp0");
    auto ch = MLPipc::client::Attach(channel_name);

    OpenMM::Platform::loadPluginsFromDirectory(
        OpenMM::Platform::getDefaultPluginsDirectory());
    registerAmoebaSerializationProxies();
    auto system = LoadXml<OpenMM::System>(system_file);
    if (system->getNumParticles() !=
        static_cast<int>(ch->header->num_atoms)) {
        throw std::runtime_error(
            "AMOEBA client: System and shm channel have different atom counts");
    }

    std::unique_ptr<OpenMM::Integrator> integrator;
    if (integrator_file.empty()) {
        integrator = std::make_unique<OpenMM::VerletIntegrator>(0.0);
    } else {
        integrator = LoadXml<OpenMM::Integrator>(integrator_file);
    }
    auto &platform = SetupPlatform(platform_name, threads, cuda_device);
    OpenMM::Context context(*system, *integrator, platform);
    ch->MarkReady();

    std::cout << "AMOEBA client attached: /dev/shm" << ch->name << " ("
              << ch->header->num_atoms << " atoms)" << std::endl;
    std::cout << "platform " << platform.getName() << ", periodic "
              << (system->usesPeriodicBoundaryConditions() ? "yes" : "no")
              << std::endl;

    const std::size_t num_atoms = ch->header->num_atoms;
    std::vector<double> positions(3 * num_atoms);
    std::vector<OpenMM::Vec3> context_positions(num_atoms);
    bool first_request = true;
    while (MLPipc::client::WaitRequest(*ch)) {
        auto &channel = *ch;
        const bool want_energy =
            (channel.header->flags & MLPipc::kFlagEnergy) != 0;
        const bool want_forces =
            (channel.header->flags & MLPipc::kFlagForces) != 0;
        if (want_energy || want_forces) {
            std::copy_n(channel.data, positions.size(), positions.data());
            for (std::size_t atom = 0; atom < num_atoms; ++atom) {
                context_positions[atom] =
                    OpenMM::Vec3(positions[3 * atom], positions[3 * atom + 1],
                                 positions[3 * atom + 2]);
            }
            context.setPositions(context_positions);

            int state_flags = 0;
            if (want_energy) { state_flags |= OpenMM::State::Energy; }
            if (want_forces) { state_flags |= OpenMM::State::Forces; }
            const OpenMM::State state = context.getState(state_flags);
            if (want_energy) {
                channel.header->energy = state.getPotentialEnergy();
            }
            if (want_forces) {
                const auto &forces = state.getForces();
                for (std::size_t atom = 0; atom < num_atoms; ++atom) {
                    channel.data[3 * atom] = forces[atom][0];
                    channel.data[3 * atom + 1] = forces[atom][1];
                    channel.data[3 * atom + 2] = forces[atom][2];
                }
            }
            if (first_request) {
                std::cout << "First AMOEBA calculation completed";
                if (want_energy) {
                    std::cout << ", energy " << channel.header->energy
                              << " kJ/mol";
                }
                std::cout << std::endl;
            }
        }
        first_request = false;
        MLPipc::client::Respond(channel);
    }

    std::cout << "AMOEBA client: server shutdown, exit." << std::endl;
    return 0;
}
