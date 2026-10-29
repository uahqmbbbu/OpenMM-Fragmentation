#include <cstdlib>
#include <iostream>

#include "ReferenceModifyKernel.h"

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/OpenMMException.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

auto Modify::ReferenceModifyKernel::initialize(const OpenMM::System &system,
                                               const ModifyForce &force)
    -> void {
    (void)system;
    solute_context = &force.getSoluteContext();
    auto &solute_system = solute_context->getSystem();

    N = static_cast<int>(solute_system.getNumParticles());
    solute_to_full = force.getSoluteToFull();
    nb_i = force.getNonbondedI();
    nb_j = force.getNonbondedJ();
    solute_positions.resize(N);

    // 非键计算流程
    cut_coul = force.getCutCoul();
    cut_vdwl = force.getCutVdwl();
    if (cut_coul <= 0.0 || cut_vdwl <= 0.0) {
        throw OpenMM::OpenMMException("ModifyForce: cutoff must be positive");
    }
    if (cut_coul < 0.8 || cut_vdwl < 0.8) {
        std::cerr << "ModifyForce: warning: cutoff below 0.8 nm may be too small "
                  << "(Coulomb: " << cut_coul << " nm, vdW: " << cut_vdwl
                  << " nm)" << std::endl;
    }
    cutsq_coul = cut_coul * cut_coul;
    cutsq_vdwl = cut_vdwl * cut_vdwl;

    extractNonbondedParameters(solute_system);
    if (!use_amoeba) {
        buildAmberMatrix();
        amber_pair_function = selectAmberPairFunction();
        nonbonded_function = &ReferenceModifyKernel::computeAmberNonbonded;
    } else {
        nonbonded_function = &ReferenceModifyKernel::computeAmoebaNonbonded;
    }

    // MLP计算channel
    channel = &force.getChannel();
    if (const char *env = std::getenv("MLP_SHM_TIMEOUT_MS")) {
        timeout_ms = std::atol(env);
    }
    if (static_cast<MLPipc::u32>(N) != channel->header->num_atoms) {
        throw OpenMM::OpenMMException(
            "ModifyForce: solute atom count does not match shm channel");
    }

    std::cout << "MLP shm channel ready: /dev/shm" << channel->name << " ("
              << channel->header->num_atoms
              << " atoms). Waiting for client attach..." << std::endl;
    if (!MLPipc::server::WaitClientReady(*channel, timeout_ms)) {
        throw OpenMM::OpenMMException(
            "ModifyForce: no client attached to /dev/shm" + channel->name +
            " within timeout");
    }
    std::cout << "MLP shm client attached." << std::endl;
}

auto Modify::ReferenceModifyKernel::execute(OpenMM::ContextImpl &context,
                                            bool includeForces,
                                            bool includeEnergy, int) -> double {
    const auto &data =
        *reinterpret_cast<OpenMM::ReferencePlatform::PlatformData *>(
            context.getPlatformData());
    auto *pos_ptr = data.positions->data();
    auto &forces = *data.forces;

    // 全体系坐标→纯溶质坐标
    for (std::size_t i = 0; i < N; ++i) {
        solute_positions[i] = pos_ptr[solute_to_full[i]];
    }

    // MM计算
    solute_context->setPositions(solute_positions);
    const OpenMM::State solute_state =
        solute_context->getState(OpenMM::State::Energy | OpenMM::State::Forces);

    energy_mm = solute_state.getPotentialEnergy();
    forces_mm = solute_state.getForces();

    // 长程非键计算
    ind_dipoles.clear();
    if (use_amoeba) {
        const_cast<OpenMM::AmoebaMultipoleForce *>(amoeba_multipole)
            ->getInducedDipoles(*solute_context, ind_dipoles);
    }
    energy_nb = 0.0;
    forces_nb.assign(N, OpenMM::Vec3(0.0, 0.0, 0.0));
    (this->*nonbonded_function)(solute_positions);

    MLPipc::server::Request(*channel,
                            reinterpret_cast<double *>(solute_positions.data()),
                            includeEnergy, includeForces);
    if (!MLPipc::server::WaitResponse(*channel, timeout_ms)) {
        throw OpenMM::OpenMMException(
            "ModifyForce: client response timeout on /dev/shm" + channel->name +
            " (request #" +
            std::to_string(channel->header->request_seq.load()) + ")");
    }
    auto *forces_mlp_ptr = channel->data;

    if (includeForces) {
#pragma omp parallel for
        for (std::size_t i = 0; i < N; ++i) {
            forces[solute_to_full[i]][0] +=
                -forces_mm[i][0] + forces_nb[i][0] + forces_mlp_ptr[3 * i + 0];
            forces[solute_to_full[i]][1] +=
                -forces_mm[i][1] + forces_nb[i][1] + forces_mlp_ptr[3 * i + 1];
            forces[solute_to_full[i]][2] +=
                -forces_mm[i][2] + forces_nb[i][2] + forces_mlp_ptr[3 * i + 2];
        }
    }
    return includeEnergy ? -energy_mm + energy_nb + channel->header->energy
                         : 0.0;
}
