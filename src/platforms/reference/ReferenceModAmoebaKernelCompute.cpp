#include "ReferenceModAmoebaElectrostatic.h"
#include "ReferenceModAmoebaKernel.h"
#include "ReferenceModAmoebaLocalFrame.h"
#include "ReferenceModAmoebaVdw.h"

#include <algorithm>

auto Modify::ReferenceModAmoebaKernel::updateSites() -> void {
    for (int i = 0; i < N; ++i) {
        const auto &site = multipole_sites[i];
        auto &lab = lab_multipoles[i];
        lab.position = solute_positions[i];
        lab.multipole = amoeba::RotateToLabFrame(site, i, solute_positions);
        lab.induced_dipole = solute_induced_dipoles[i];
        lab.thole = site.thole;
        lab.damping_factor = site.damping_factor;

        const auto &vdw = vdw_sites[i];
        if (vdw.reduction == 0.0) {
            vdw_positions[i] = solute_positions[i];
        } else {
            const auto &parent = solute_positions[vdw.parent];
            vdw_positions[i] =
                parent + vdw.reduction * (solute_positions[i] - parent);
        }
    }
}

// vdW 力作用在缩减位点上，按杠杆关系分给原子本身和 parent
auto Modify::ReferenceModAmoebaKernel::addVdwForce(int particle,
                                                   const OpenMM::Vec3 &force)
    -> void {
    const auto &vdw = vdw_sites[particle];
    if (vdw.parent == particle) {
        forces[particle] += force;
    } else {
        forces[particle] += vdw.reduction * force;
        forces[vdw.parent] += (1.0 - vdw.reduction) * force;
    }
}

auto Modify::ReferenceModAmoebaKernel::computeInteractions() -> void {
    energy = 0.0;
    std::ranges::fill(forces, OpenMM::Vec3());
    std::ranges::fill(torques, OpenMM::Vec3());

    updateSites();

    for (const auto &pair : pairs) {
        const int i = pair.i;
        const int j = pair.j;

        const auto multipole =
            amoeba::ComputeMultipolePair(lab_multipoles[i], lab_multipoles[j]);
        energy += multipole.energy;
        forces[i] += multipole.force_i;
        forces[j] += multipole.force_j;
        torques[i] += multipole.torque_i;
        torques[j] += multipole.torque_j;

        const auto vdw =
            amoeba::ComputeBuffered147(vdw_positions[i] - vdw_positions[j],
                                       pair.epsilon, pair.sigma, vdw_cutoff_sq);
        energy += vdw.energy;
        addVdwForce(i, vdw.force_i);
        addVdwForce(j, vdw.force_j);
    }

    for (int i = 0; i < N; ++i) {
        amoeba::MapTorqueToForces(multipole_sites[i], i, solute_positions,
                                  torques[i], forces);
    }
}
