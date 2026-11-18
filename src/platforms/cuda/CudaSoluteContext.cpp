#include "CudaSoluteContext.h"
#include "platforms/common/SoluteContext.h"

#include <algorithm>

auto Modify::CudaSoluteContext::initialize(OpenMM::CudaContext &context,
                                           int num_atoms) -> void {
    cu = &context;
    cu->setAsCurrent();
    transfer.initialize(*cu);

    N = num_atoms;
    const auto packed = 4 * static_cast<std::size_t>(std::max(N, 1));
    positions.resize(N);
    packed_positions.resize(packed);
    packed_forces.resize(packed);
    device_positions.initialize<double>(*cu, packed, "modifySolutePositions");
    device_forces.initialize<double>(*cu, packed, "modifySoluteForces");
}

auto Modify::CudaSoluteContext::setPositions(OpenMM::ContextImpl &full_context,
                                             CudaAtomMapping &atom_map,
                                             OpenMM::Context &solute_context)
    -> void {
    transfer.gather(*cu, atom_map, device_positions, N);
    device_positions.download(packed_positions);
    for (int i = 0; i < N; ++i) {
        positions[i] =
            OpenMM::Vec3(packed_positions[4 * i], packed_positions[4 * i + 1],
                         packed_positions[4 * i + 2]);
    }
    SetSoluteContextPositions(full_context, solute_context, positions);
}

auto Modify::CudaSoluteContext::addForces(
    CudaAtomMapping &atom_map, const std::vector<OpenMM::Vec3> &forces,
    double scale) -> void {
    for (int i = 0; i < N; ++i) {
        packed_forces[4 * i + 0] = forces[i][0];
        packed_forces[4 * i + 1] = forces[i][1];
        packed_forces[4 * i + 2] = forces[i][2];
        packed_forces[4 * i + 3] = 0.0;
    }
    cu->setAsCurrent();
    device_forces.upload(packed_forces);
    transfer.scatter(*cu, atom_map.getDeviceArray(), device_forces, N, scale);
}
