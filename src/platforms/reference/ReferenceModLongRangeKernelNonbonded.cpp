#include "ReferenceModLongRangeKernel.h"

#include <openmm/OpenMMException.h>

auto Modify::ReferenceModLongRangeKernel::computeAmoebaNonbonded(
    const std::vector<OpenMM::Vec3> &) -> void {
    throw OpenMM::OpenMMException(
        "ModLongRange: AMOEBA nonbonded calculation is not implemented");
}

auto Modify::ReferenceModLongRangeKernel::computeAmberNonbonded(
    const std::vector<OpenMM::Vec3> &positions) -> void {

    for (std::size_t k = 0; k < nb_i.size(); ++k) {
        const int i = nb_i[k];
        const int j = nb_j[k];

        const nonbonded::Vec3 r_ij{positions[i][0] - positions[j][0],
                                   positions[i][1] - positions[j][1],
                                   positions[i][2] - positions[j][2]};
        auto result = amber_pair_function(r_ij, qq[k], lj1[k], lj2[k], lj3[k],
                                          lj4[k], cutsq_coul, cutsq_vdwl);

        energy_nb += result.energy;
        for (int axis = 0; axis < 3; ++axis) {
            forces_nb[i][axis] += result.force_i[axis];
            forces_nb[j][axis] += result.force_j[axis];
        }
    }
}
