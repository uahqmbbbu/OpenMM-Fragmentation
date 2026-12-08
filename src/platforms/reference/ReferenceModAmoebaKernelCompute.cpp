#include "ReferenceModAmoebaElectrostatic.h"
#include "ReferenceModAmoebaKernel.h"
#include "ReferenceModAmoebaLocalFrame.h"
#include "ReferenceModAmoebaVdw.h"

#include "unit.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <tuple>
#include <utility>

#include <openmm/OpenMMException.h>

auto Modify::ReferenceModAmoebaKernel::updateSites() -> void {
    for (int i = 0; i < N; ++i) {
        const auto &site = multipole_sites[i];
        auto &lab = lab_multipoles[i];
        lab.position = solute_positions[i];
        lab.multipole = amoeba::RotateToLabFrame(site, i, solute_positions);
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

// G_i 为 S 上的永久多极场。Direct：nu_i = alpha_i G_i / kc，使
// E_ind = -nu·G + kc nu·alpha^-1·nu / 2 取极小，极小值 -nu·G / 2 即
// ComputeMultipolePair 中的 perm–ind 能量。Mutual：见 solveMutualDipoles
auto Modify::ReferenceModAmoebaKernel::induceDipoles() -> void {
    std::ranges::fill(fields, OpenMM::Vec3());
    for (const auto &pair : pairs) {
        const auto result = amoeba::ComputeMultipolePair(
            lab_multipoles[pair.i], lab_multipoles[pair.j]);
        fields[pair.i] += result.field_i;
        fields[pair.j] += result.field_j;
    }
    if (polarization.mutual) {
        solveMutualDipoles();
    } else {
        for (int i = 0; i < N; ++i) {
            induced_dipoles[i] = fields[i] * (multipole_sites[i].polarity /
                                              unit::INV_4PI_EPSILON0);
        }
    }
    for (int i = 0; i < N; ++i) {
        lab_multipoles[i].induced_dipole = induced_dipoles[i];
    }
}

// result = T dipoles：其余全部溶质原子的偶极在 i 处的场。遍历溶质的全部
// N(N-1)/2 个原子对，片段内的原子对同样计入，与 OpenMM 原生诱导场一样不做
// 共价排除或缩放（mutual 的 uScale 恒为 1）
auto Modify::ReferenceModAmoebaKernel::applyDipoleField(
    const std::vector<OpenMM::Vec3> &dipoles, std::vector<OpenMM::Vec3> &result)
    -> void {
    std::ranges::fill(result, OpenMM::Vec3());
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            const auto field = amoeba::ComputeDipoleFieldPair(
                lab_multipoles[i], lab_multipoles[j], dipoles[i], dipoles[j]);
            result[i] += field.field_i;
            result[j] += field.field_j;
        }
    }
}

// 解 A nu = G，A = kc alpha^-1 - T 为完整溶质的极化矩阵（T 含全部溶质原子
// 对，见 applyDipoleField），G 只含 S 上的永久场；即极化泛函
// F[nu] = E_pp - nu·G + nu·A·nu / 2 的驻点 nu = alpha (G + T nu) / kc。
// 预条件共轭梯度，预条件子 M^-1 = alpha / kc，于是预条件残差
// z = alpha (G + T nu) / kc - nu 正是 Jacobi 一步的偶极修正，其 RMS（Debye）
// 与 OpenMM 的收敛判据相同。alpha = 0 的原子 z、p 恒为零，nu 保持为零，不需要
// alpha^-1。初值取上一步的 nu。
// 成对公式的能量 E_pp - nu·G / 2 只在精确驻点上等于 F[nu]，对 SCF 误差是
// 一阶的；F[nu] = E_pp - nu·G / 2 - nu·r / 2（r = G - A nu 为残差，已含
// 片段内的偶极耦合），补上 residual_energy = -nu·r / 2 后能量误差为二阶。
// A 在标准参数与正常几何下正定，但并非无条件成立：负曲率与 NaN 分别报错
auto Modify::ReferenceModAmoebaKernel::solveMutualDipoles() -> void {
    constexpr double kc = unit::INV_4PI_EPSILON0;
    const auto alpha = [this](int i) { return multipole_sites[i].polarity; };
    // q = A p，只在 alpha > 0 的原子上有意义（p 在其余原子上为零）
    const auto apply_a = [&](int i, const OpenMM::Vec3 &p,
                             const OpenMM::Vec3 &tp) {
        return alpha(i) > 0.0 ? p * (kc / alpha(i)) - tp : -tp;
    };
    const auto precondition = [&]() {
        double rz = 0.0;
        double zz = 0.0;
        for (int i = 0; i < N; ++i) {
            preconditioned[i] = residual[i] * (alpha(i) / kc);
            rz += residual[i].dot(preconditioned[i]);
            zz += preconditioned[i].dot(preconditioned[i]);
        }
        return std::pair{rz, zz};
    };
    const auto rms_debye = [this](double zz) {
        return std::sqrt(zz / N) * amoeba::DEBYE_PER_E_NM;
    };

    applyDipoleField(induced_dipoles, dipole_field);
    for (int i = 0; i < N; ++i) {
        residual[i] =
            fields[i] - apply_a(i, induced_dipoles[i], dipole_field[i]);
    }
    auto [rz, zz] = precondition();
    direction = preconditioned;

    for (int iteration = 0;; ++iteration) {
        if (rms_debye(zz) < polarization.target_epsilon) {
            residual_energy = 0.0;
            for (int i = 0; i < N; ++i) {
                residual_energy -= 0.5 * induced_dipoles[i].dot(residual[i]);
            }
            return;
        }
        // 失败时清零 nu，之后的求值不以发散的偶极为初值
        if (iteration >= polarization.max_iterations) {
            std::ranges::fill(induced_dipoles, OpenMM::Vec3());
            throw OpenMM::OpenMMException(
                "ModAmoeba: inter-fragment induced dipoles did not converge "
                "after " +
                std::to_string(iteration) + " iterations");
        }
        applyDipoleField(direction, dipole_field);
        double pq = 0.0;
        for (int i = 0; i < N; ++i) {
            pq += direction[i].dot(apply_a(i, direction[i], dipole_field[i]));
        }
        // 先查非有限值：pq = +Inf 时 pq > 0 成立，不能靠非正定分支捕获
        if (!std::isfinite(pq)) {
            std::ranges::fill(induced_dipoles, OpenMM::Vec3());
            throw OpenMM::OpenMMException(
                "ModAmoeba: inter-fragment polarization produced a "
                "non-finite value (NaN or Inf in positions or dipoles)");
        }
        if (pq <= 0.0) {
            std::ranges::fill(induced_dipoles, OpenMM::Vec3());
            throw OpenMM::OpenMMException(
                "ModAmoeba: inter-fragment polarization is not positive "
                "definite");
        }
        const double step = rz / pq;
        for (int i = 0; i < N; ++i) {
            induced_dipoles[i] += direction[i] * step;
            residual[i] -= apply_a(i, direction[i], dipole_field[i]) * step;
        }
        const double rz_old = rz;
        std::tie(rz, zz) = precondition();
        const double beta = rz / rz_old;
        for (int i = 0; i < N; ++i) {
            direction[i] = preconditioned[i] + direction[i] * beta;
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
    induceDipoles();
    energy += residual_energy;

    // S 上：永久–永久、永久–诱导静电（含力矩）与 vdW
    for (const auto &pair : pairs) {
        const int i = pair.i;
        const int j = pair.j;

        const auto multipole =
            amoeba::ComputeMultipolePair(lab_multipoles[i], lab_multipoles[j],
                                         pair.mscale);
        energy += multipole.energy;
        forces[i] += multipole.force_i;
        forces[j] += multipole.force_j;
        torques[i] += multipole.torque_i;
        torques[j] += multipole.torque_j;

        const auto vdw =
            amoeba::ComputeVdwPair(vdw_positions[i] - vdw_positions[j],
                                   pair.epsilon, pair.sigma, vdw_potential);
        energy += vdw.energy;
        addVdwForce(i, vdw.force_i);
        addVdwForce(j, vdw.force_j);
    }

    // 全部溶质原子对：诱导偶极之间的力（固定 nu 的 Hellmann–Feynman 力，
    // S 上不另算）。其能量已含在 -nu·G / 2 与 residual_energy 中，不再累加
    if (polarization.mutual) {
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                const auto induced = amoeba::ComputeInducedDipolePairForce(
                    lab_multipoles[i], lab_multipoles[j]);
                forces[i] += induced.force_i;
                forces[j] += induced.force_j;
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        amoeba::MapTorqueToForces(multipole_sites[i], i, solute_positions,
                                  torques[i], forces);
    }
}
