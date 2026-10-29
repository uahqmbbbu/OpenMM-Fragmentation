#include <cmath>

#include "nonbonded/permanent_multipole.h"

namespace nonbonded {
namespace {

struct InteractionTensors {
    double t0{0.0};
    Vec3 t1{};
    Mat3 t2{};
    std::array<double, 27> t3{};
    std::array<double, 81> t4{};
    std::array<double, 243> t5{};
};

auto MakeInteractionTensors(const Vec3 &r) -> InteractionTensors {
    const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    const double rinv = 1.0 / std::sqrt(r2);
    const double r3 = rinv * rinv * rinv;
    const double r5 = r3 * rinv * rinv;
    const double r7 = r5 * rinv * rinv;
    const double r9 = r7 * rinv * rinv;
    const double r11 = r9 * rinv * rinv;

    InteractionTensors tensor;
    tensor.t0 = rinv;
    for (int a = 0; a < 3; ++a) {
        tensor.t1[a] = -r[a] * r3;
        for (int b = 0; b < 3; ++b) {
            tensor.t2[3 * a + b] = 3.0 * r[a] * r[b] * r5 - (a == b ? r3 : 0.0);
            for (int c = 0; c < 3; ++c) {
                const double delta_x = (a == b ? r[c] : 0.0) +
                                       (a == c ? r[b] : 0.0) +
                                       (b == c ? r[a] : 0.0);
                tensor.t3[(3 * a + b) * 3 + c] =
                    -15.0 * r[a] * r[b] * r[c] * r7 + 3.0 * delta_x * r5;
                for (int d = 0; d < 3; ++d) {
                    const double delta_xx = (a == b ? r[c] * r[d] : 0.0) +
                                            (a == c ? r[b] * r[d] : 0.0) +
                                            (a == d ? r[b] * r[c] : 0.0) +
                                            (b == c ? r[a] * r[d] : 0.0) +
                                            (b == d ? r[a] * r[c] : 0.0) +
                                            (c == d ? r[a] * r[b] : 0.0);
                    const double delta_delta = (a == b && c == d ? 1.0 : 0.0) +
                                               (a == c && b == d ? 1.0 : 0.0) +
                                               (a == d && b == c ? 1.0 : 0.0);
                    tensor.t4[((3 * a + b) * 3 + c) * 3 + d] =
                        105.0 * r[a] * r[b] * r[c] * r[d] * r9 -
                        15.0 * delta_xx * r7 + 3.0 * delta_delta * r5;
                    for (int e = 0; e < 3; ++e) {
                        const int indices[5] = {a, b, c, d, e};
                        double delta_xxx = 0.0;
                        double delta_delta_x = 0.0;
                        for (int p = 0; p < 5; ++p) {
                            for (int q = p + 1; q < 5; ++q) {
                                if (indices[p] != indices[q]) { continue; }
                                double remainder = 1.0;
                                for (int k = 0; k < 5; ++k) {
                                    if (k != p && k != q) {
                                        remainder *= r[indices[k]];
                                    }
                                }
                                delta_xxx += remainder;
                                for (int s = p + 1; s < 5; ++s) {
                                    for (int u = s + 1; u < 5; ++u) {
                                        if (s == q || u == q ||
                                            indices[s] != indices[u]) {
                                            continue;
                                        }
                                        int remaining = -1;
                                        for (int k = 0; k < 5; ++k) {
                                            if (k != p && k != q && k != s &&
                                                k != u) {
                                                remaining = k;
                                            }
                                        }
                                        delta_delta_x += r[indices[remaining]];
                                    }
                                }
                            }
                        }
                        tensor.t5[(((3 * a + b) * 3 + c) * 3 + d) * 3 + e] =
                            -945.0 * r[a] * r[b] * r[c] * r[d] * r[e] * r11 +
                            105.0 * delta_xxx * r9 - 15.0 * delta_delta_x * r7;
                    }
                }
            }
        }
    }
    return tensor;
}

auto ComputeEnergy(const Multipole &i, const Multipole &j,
                   const InteractionTensors &tensor) -> double {
    double energy = i.charge * j.charge * tensor.t0;
    for (int a = 0; a < 3; ++a) {
        energy +=
            (i.dipole[a] * j.charge - i.charge * j.dipole[a]) * tensor.t1[a];
        for (int b = 0; b < 3; ++b) {
            energy += (i.charge * j.quadrupole[3 * a + b] +
                       i.quadrupole[3 * a + b] * j.charge -
                       i.dipole[a] * j.dipole[b]) *
                      tensor.t2[3 * a + b];
            for (int c = 0; c < 3; ++c) {
                energy += (i.dipole[a] * j.quadrupole[3 * b + c] -
                           i.quadrupole[3 * b + c] * j.dipole[a]) *
                          tensor.t3[(3 * a + b) * 3 + c];
                for (int d = 0; d < 3; ++d) {
                    energy += i.quadrupole[3 * a + b] *
                              j.quadrupole[3 * c + d] *
                              tensor.t4[((3 * a + b) * 3 + c) * 3 + d];
                }
            }
        }
    }
    return energy;
}

auto LeviCivita(int a, int b, int c) -> int {
    if (a == b || b == c || a == c) { return 0; }
    const bool even = (a == 0 && b == 1 && c == 2) ||
                      (a == 1 && b == 2 && c == 0) ||
                      (a == 2 && b == 0 && c == 1);
    return even ? 1 : -1;
}

auto RotateDipole(const Vec3 &dipole, int axis) -> Vec3 {
    Vec3 rotated{};
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            rotated[a] += LeviCivita(a, axis, b) * dipole[b];
        }
    }
    return rotated;
}

auto RotateQuadrupole(const Mat3 &quadrupole, int axis) -> Mat3 {
    Mat3 rotated{};
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            for (int c = 0; c < 3; ++c) {
                rotated[3 * a + b] +=
                    LeviCivita(a, axis, c) * quadrupole[3 * c + b] -
                    LeviCivita(c, b, axis) * quadrupole[3 * a + c];
            }
        }
    }
    return rotated;
}

} // namespace

auto ComputeMultipolePair(const Vec3 &r_ij, const Multipole &i,
                          const Multipole &j, double coupling)
    -> MultipolePairResult {
    const auto tensor = MakeInteractionTensors(r_ij);
    const double energy = ComputeEnergy(i, j, tensor);

    MultipolePairResult result;
    result.energy = coupling * energy;
    for (int a = 0; a < 3; ++a) {
        result.force_i[a] = -coupling * i.charge * j.charge * tensor.t1[a];
    }
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            result.force_i[b] -=
                coupling * (i.dipole[a] * j.charge - i.charge * j.dipole[a]) *
                tensor.t2[3 * a + b];
            for (int c = 0; c < 3; ++c) {
                result.force_i[c] -= coupling *
                                     (i.charge * j.quadrupole[3 * a + b] +
                                      i.quadrupole[3 * a + b] * j.charge -
                                      i.dipole[a] * j.dipole[b]) *
                                     tensor.t3[(3 * a + b) * 3 + c];
                for (int d = 0; d < 3; ++d) {
                    result.force_i[d] -=
                        coupling *
                        (i.dipole[a] * j.quadrupole[3 * b + c] -
                         i.quadrupole[3 * b + c] * j.dipole[a]) *
                        tensor.t4[((3 * a + b) * 3 + c) * 3 + d];
                    for (int e = 0; e < 3; ++e) {
                        result.force_i[e] -=
                            coupling * i.quadrupole[3 * a + b] *
                            j.quadrupole[3 * c + d] *
                            tensor.t5[(((3 * a + b) * 3 + c) * 3 + d) * 3 + e];
                    }
                }
            }
        }
    }

    for (int axis = 0; axis < 3; ++axis) {
        auto rotated_i = i;
        rotated_i.charge = 0.0;
        rotated_i.dipole = RotateDipole(i.dipole, axis);
        rotated_i.quadrupole = RotateQuadrupole(i.quadrupole, axis);
        result.torque_i[axis] = -coupling * ComputeEnergy(rotated_i, j, tensor);

        auto rotated_j = j;
        rotated_j.charge = 0.0;
        rotated_j.dipole = RotateDipole(j.dipole, axis);
        rotated_j.quadrupole = RotateQuadrupole(j.quadrupole, axis);
        result.torque_j[axis] = -coupling * ComputeEnergy(i, rotated_j, tensor);
    }
    return result;
}

} // namespace nonbonded
