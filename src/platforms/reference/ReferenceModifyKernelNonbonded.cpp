#include "ReferenceModifyKernel.h"

auto Modify::ReferenceModifyKernel::selectNonbondedMethod() -> PairFunction {
    if (use_amoeba) {
        return &ReferenceModifyKernel::computeAmoebaNonbonded;
    } else {
        return &ReferenceModifyKernel::computeAmberNonbonded;
    }
}

auto Modify::ReferenceModifyKernel::computeAmberNonbonded(
    const std::vector<OpenMM::Vec3> &positions) -> void {
    energy_nb = 0.0;
    forces_nb.assign(positions.size(), OpenMM::Vec3(0.0, 0.0, 0.0));
    if (use_amoeba) { return; }
    if (nb_i.size() != nb_j.size() || qq.size() != nb_i.size() ||
        lj1.size() != nb_i.size() || lj2.size() != nb_i.size() ||
        lj3.size() != nb_i.size() || lj4.size() != nb_i.size()) {
        throw OpenMM::OpenMMException(
            "ModifyForce: inconsistent AMBER pair parameter sizes");
    }

    for (std::size_t k = 0; k < nb_i.size(); ++k) {
        const int i = nb_i[k];
        const int j = nb_j[k];
        if (i < 0 || j < 0 || static_cast<std::size_t>(i) >= positions.size() ||
            static_cast<std::size_t>(j) >= positions.size()) {
            throw OpenMM::OpenMMException(
                "ModifyForce: nonbonded pair index is out of range");
        }
        if (i == j) { continue; }

        const nonbonded::Vec3 r_ij{positions[i][0] - positions[j][0],
                                   positions[i][1] - positions[j][1],
                                   positions[i][2] - positions[j][2]};
        const auto coulomb =
            cutsq_coul > 0.0
                ? nonbonded::ComputeCoulomb(r_ij, qq[k], cutsq_coul)
                : nonbonded::ComputeCoulomb(r_ij, qq[k]);
        const auto vdw =
            cutsq_vdwl > 0.0
                ? nonbonded::ComputeVdwl(r_ij, lj1[k], lj2[k], lj3[k], lj4[k],
                                         cutsq_vdwl)
                : nonbonded::ComputeVdwl(r_ij, lj1[k], lj2[k], lj3[k], lj4[k]);
        energy_nb -= coulomb.energy + vdw.energy;
        for (int axis = 0; axis < 3; ++axis) {
            forces_nb[i][axis] -= coulomb.force_i[axis] + vdw.force_i[axis];
            forces_nb[j][axis] -= coulomb.force_j[axis] + vdw.force_j[axis];
        }
    }
}
