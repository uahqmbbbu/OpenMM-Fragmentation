#pragma once
#ifndef FRAGCALCULATOR_NUCLEIC_H_
#define FRAGCALCULATOR_NUCLEIC_H_

// 核酸 EE-GMFCC 的一步计算. 三步彼此分开:
//   EvalModel  每步覆盖模型坐标, 取回模型能量和力, 折碎片符号并做帽氢链式回传
//   EvalDeduct 每步只算扣除对的经典能量和力, 这是要扣掉的量, 此处不取负
//   Compute    串起这两步. 两步都只读坐标, 互不写对方的缓冲; 读完后把
//              model - deduct 写进 energy / forces
// energy 与 forces 就是共享内存里的那两处. forces 可以和 positions 是同一块,
// 所以必须先读完坐标再写. 计算器不碰通道本身.

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "fragcalculator/nucleic_model_input.h"
#include "fragcalculator/nucleic_nb_deduct.h"
#include "inferencer/mace.h"
#include "nonbonded/calc.h"

class NucleicCalculator {
  public:
    NucleicCalculator(const NucleicFragment &fragment,
                      const nonbonded::NonbondedMatrix &matrix,
                      nonbonded::NonbondedMethod method, double cutoff,
                      const std::string &model_path, const std::string &device,
                      const std::string &precision, int batch_size);

    [[nodiscard]] auto has_model() const -> bool { return model != nullptr; }
    [[nodiscard]] auto r_max() const -> double {
        return model == nullptr ? 0.0 : model->r_max;
    }

    auto Compute(const double *positions, const double *box9, bool want_energy,
                 bool want_forces, double *energy, double *forces) -> void;

    MaceInput maceinput;
    DeductPairs deduct;

  private:
    int N{0};
    std::size_t N3{0};
    std::vector<ModelFrag> mfrags;

    nonbonded::PairFunction pair_fn{nullptr};
    double cutsq{0.0};

    std::unique_ptr<MaceInferencer> model;

    // 两步各自的力, 长度 3 * num_atoms. 不要力时清空, 避免和上一步混在一起.
    std::vector<double> model_forces;
    std::vector<double> deduct_forces;

    [[nodiscard]] auto EvalModel(const double *positions, bool want_forces)
        -> double;
    [[nodiscard]] auto EvalDeduct(const double *positions, bool want_forces)
        -> double;

    static auto AddVec3(std::vector<double> &acc, int atom, double x, double y,
                        double z) -> void;
};

inline NucleicCalculator::NucleicCalculator(
    const NucleicFragment &fragment, const nonbonded::NonbondedMatrix &matrix,
    nonbonded::NonbondedMethod method, double cutoff,
    const std::string &model_path, const std::string &device,
    const std::string &precision, int batch_size)
    : N(matrix.n), N3(static_cast<std::size_t>(matrix.n) * 3),
      cutsq(cutoff * cutoff), pair_fn(nonbonded::SelectPairFunction(method)) {
    maceinput = BuildNucleicModelInput(fragment, N, mfrags);
    deduct = BuildNucleicDeductPairs(fragment, matrix, N);

    if (!model_path.empty()) {
        model = std::make_unique<MaceInferencer>(model_path, device, precision,
                                                 batch_size);
        // 结构组成不再变, 让推理服务按这份输入建缓存与缓冲
        model->Prepare(maceinput);
    }
}

inline auto NucleicCalculator::AddVec3(std::vector<double> &acc, int atom,
                                       double x, double y, double z) -> void {
    const auto base = 3 * static_cast<std::size_t>(atom);
    acc[base] += x;
    acc[base + 1] += y;
    acc[base + 2] += z;
}

inline auto NucleicCalculator::EvalModel(const double *positions,
                                         bool want_forces) -> double {
    UpdateNucleicCoordinates(mfrags, maceinput, positions);
    const MaceOutput maceout = model->Forward(maceinput);

    if (want_forces) { model_forces.assign(N3, 0.0); }

    double energy = 0.0;
    for (std::size_t s = 0; s < mfrags.size(); ++s) {
        const auto &mfrag = mfrags[s];
        const double factor = mfrag.sign;
        energy += factor * maceout.energy[s];
        if (!want_forces) { continue; }

        const double *f = maceout.forces.data() + 3 * mfrag.atom_begin;
        for (std::size_t a = 0; a < mfrag.atoms.size(); ++a) {
            AddVec3(model_forces, mfrag.atoms[a], factor * f[3 * a],
                    factor * f[3 * a + 1], factor * f[3 * a + 2]);
        }

        // x_H = x_root + (L/r)(x_con - x_root)
        // F_con  += (L/r)(F_H - u (u·F_H))
        // F_root += F_H - 那一项,  u = (x_con - x_root) / r
        for (const auto &cap : mfrag.caps) {
            const auto main = Ptr2Vec3(positions, cap.root);
            const auto con = Ptr2Vec3(positions, cap.con);
            const double dx = con[0] - main[0];
            const double dy = con[1] - main[1];
            const double dz = con[2] - main[2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r == 0.0) {
                throw std::runtime_error(
                    "NucleicCalculator: cap hydrogen anchors coincide");
            }
            const double inv_r = 1.0 / r;
            const double ux = dx * inv_r;
            const double uy = dy * inv_r;
            const double uz = dz * inv_r;
            const double *fh = f + 3 * cap.local;
            const double fx = factor * fh[0];
            const double fy = factor * fh[1];
            const double fz = factor * fh[2];
            const double udot = ux * fx + uy * fy + uz * fz;
            const double scale = cap.length * inv_r;
            const double tx = scale * (fx - ux * udot);
            const double ty = scale * (fy - uy * udot);
            const double tz = scale * (fz - uz * udot);
            AddVec3(model_forces, cap.con, tx, ty, tz);
            AddVec3(model_forces, cap.root, fx - tx, fy - ty, fz - tz);
        }
    }
    return energy;
}

inline auto NucleicCalculator::EvalDeduct(const double *positions,
                                          bool want_forces) -> double {
    if (want_forces) { deduct_forces.assign(N3, 0.0); }

    double energy = 0.0;
    for (std::size_t idx = 0; idx < deduct.i.size(); ++idx) {
        const int p1 = deduct.i[idx];
        const int p2 = deduct.j[idx];
        const auto vi = Ptr2Vec3(positions, p1);
        const auto vj = Ptr2Vec3(positions, p2);
        const double dx = vi[0] - vj[0];
        const double dy = vi[1] - vj[1];
        const double dz = vi[2] - vj[2];
        const double rsq = dx * dx + dy * dy + dz * dz;

        const auto pair =
            pair_fn(rsq, cutsq, deduct.qq[idx], deduct.lj1[idx],
                    deduct.lj2[idx], deduct.lj3[idx], deduct.lj4[idx]);
        energy += pair[0];
        if (!want_forces) { continue; }

        const double fpair = pair[1];
        const double fx = fpair * dx;
        const double fy = fpair * dy;
        const double fz = fpair * dz;
        AddVec3(deduct_forces, p1, fx, fy, fz);
        AddVec3(deduct_forces, p2, -fx, -fy, -fz);
    }
    return energy;
}

inline auto NucleicCalculator::Compute(const double *positions,
                                       const double *box9, bool want_energy,
                                       bool want_forces, double *energy,
                                       double *forces) -> void {
    (void)box9;

    const double model_energy = EvalModel(positions, want_forces);
    const double deduct_energy = EvalDeduct(positions, want_forces);

    *energy = want_energy ? model_energy - deduct_energy : 0.0;

    if (!want_forces) { return; }

    const auto n3 = model_forces.size();
    for (std::size_t k = 0; k < n3; ++k) {
        forces[k] = model_forces[k] - deduct_forces[k];
    }
}

#endif // FRAGCALCULATOR_NUCLEIC_H_
