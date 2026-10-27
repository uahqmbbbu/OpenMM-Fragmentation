#include <exception>
#include <iostream>
#include <memory>

#include "ModifyForce.h"

#include "cli-main.h"
#include "fragment/nucleic.h"
#include "fragment/serialize.h"
#include "inp.h"
#include "ipc/shm_channel.h"
#include "system-prepare.h"

extern "C" void registerReferenceModifyKernelFactories();

auto main(int argc, char *argv[]) -> int {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    const auto opt = ParseCLI(argc, argv);
    const auto inp = ParseInpFile(opt.input_file);
    auto prepared = PrepareSystems(opt, inp);

    auto nucleic = std::move(prepared.solute);
    auto full = std::move(prepared.full);
    auto nuc2full = std::move(prepared.solute_to_full);
    auto nuc_regions = std::move(prepared.solute_regions);

    PrintPreparedSystem("Full", full);
    PrintPreparedSystem("Nucleic", nucleic);
    std::cout << "Mapped solute atoms: " << nuc2full.size() << std::endl;

    NucleicFragment fragment(*nucleic.system, nuc_regions);
    fragment.Initialize();

    const auto frags_blob = frag_ser::Serialize(fragment.frags);
    const std::string shm_name = inp.GetOne("shm", "mlp0");
    auto channel = MLPipc::server::Create(
        shm_name, static_cast<MLPipc::u32>(nucleic.system->getNumParticles()),
        frags_blob);

    registerReferenceModifyKernelFactories();
    const auto initial_full_state = full.context->getState(
        OpenMM::State::Positions | OpenMM::State::Velocities);
    auto *full_platform = &full.context->getPlatform();
    full.context.reset();

    auto *modify_force = new Modify::ModifyForce(std::move(nucleic.context),
                                                 std::move(channel));
    full.system->addForce(modify_force);
    full.context = std::make_unique<OpenMM::Context>(
        *full.system, *full.integrator, *full_platform);
    ApplyFullState(*full.context, initial_full_state);

    const auto full_energy = full.context->getState(OpenMM::State::Positions |
                                                    OpenMM::State::Energy);
    std::cout << "Full MM potential energy: "
              << full_energy.getPotentialEnergy() << std::endl;
    return 0;
}
