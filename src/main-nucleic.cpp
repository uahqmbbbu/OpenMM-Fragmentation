#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "ModifyForce.h"

#include "cli-main.h"
#include "fragment/nucleic.h"
#include "fragment/serialize.h"
#include "inp.h"
#include "ipc/shm_channel.h"
#include "system-prepare.h"

extern "C" void registerReferenceModifyKernelFactories();

namespace {

struct ElementMass {
    double mass;
    int atomic_number;
};

constexpr std::array<ElementMass, 6> kElementMasses{{
    {1.008, 1},
    {12.011, 6},
    {14.007, 7},
    {15.999, 8},
    {30.974, 15},
    {32.06, 16},
}};

auto AtomicNumberFromMass(double mass, int atom) -> int;

} // namespace

auto main(int argc, char *argv[]) -> int {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    const auto opt = ParseCLI(argc, argv);
    const auto inp = ParseInpFile(opt.input_file);
    auto prepared = PrepareSystems(opt, inp);

    auto nucleic = std::move(prepared.solute);
    auto full = std::move(prepared.full);
    auto full_state = std::move(prepared.full_state);
    auto nuc2full = std::move(prepared.solute_to_full);
    auto nuc_regions = std::move(prepared.solute_regions);

    auto &solute_platform = SetupPlatform(opt.platform_names[1], opt.threads[1],
                                          opt.cuda_device[1]);
    nucleic.context = std::make_unique<OpenMM::Context>(
        *nucleic.system, *nucleic.integrator, solute_platform);
    ApplySoluteState(*nucleic.context, *full_state, nuc2full);

    PrintPreparedSystem("Nucleic", nucleic);
    std::cout << "Mapped solute atoms: " << nuc2full.size() << std::endl;

    // send shm channel to MLP client with frag info
    NucleicFragment fragment(*nucleic.system, nuc_regions);
    fragment.Initialize();

    std::vector<int> atomic_numbers(nucleic.system->getNumParticles());
    for (int atom = 0; atom < nucleic.system->getNumParticles(); ++atom) {
        atomic_numbers[atom] =
            AtomicNumberFromMass(nucleic.system->getParticleMass(atom), atom);
    }
    const auto frags_blob = frag_ser::Serialize(fragment.frags);

    const std::string shm_name = inp.GetOne("shm", "mlp0");
    auto channel = MLPipc::server::Create(
        shm_name, static_cast<MLPipc::u32>(nucleic.system->getNumParticles()),
        frags_blob, atomic_numbers);

    registerReferenceModifyKernelFactories();

    const double cut_coul = inp.GetDouble("cutoff", 0.8);
    const double cut_vdwl = inp.GetDouble("vdwcutoff", cut_coul);
    auto *modify_force = new Modify::ModifyForce(
        std::move(nucleic.context), std::move(channel), cut_coul, cut_vdwl,
        std::move(nuc2full), std::move(fragment.nb_i),
        std::move(fragment.nb_j));

    full.system->addForce(modify_force);
    auto &full_platform = SetupPlatform(opt.platform_names[0], opt.threads[0],
                                        opt.cuda_device[0]);
    full.context = std::make_unique<OpenMM::Context>(
        *full.system, *full.integrator, full_platform);
    ApplyFullState(*full.context, *full_state);
    PrintPreparedSystem("Full", full);

    const auto full_energy = full.context->getState(OpenMM::State::Positions |
                                                    OpenMM::State::Energy);
    std::cout << "Modified full potential energy: "
              << full_energy.getPotentialEnergy() << std::endl;
    return 0;
}

namespace {

auto AtomicNumberFromMass(double mass, int atom) -> int {
    int atomic_number = 0;
    double nearest = HUGE_VAL;
    for (const auto &element : kElementMasses) {
        const double distance = std::abs(mass - element.mass);
        if (distance < nearest) {
            nearest = distance;
            atomic_number = element.atomic_number;
        }
    }
    if (nearest > 0.05) {
        throw std::runtime_error(
            "MLP main: cannot infer atomic number from mass " +
            std::to_string(mass) + " at solute atom " + std::to_string(atom));
    }
    return atomic_number;
}

} // namespace
