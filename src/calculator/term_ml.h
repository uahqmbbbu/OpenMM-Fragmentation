#pragma once
#ifndef FRAGCALCULATOR_ML_TERM_H_
#define FRAGCALCULATOR_ML_TERM_H_

// 模型碎片项: 每步覆盖模型坐标, 取回模型能量和力, 折碎片符号并做帽氢
// 链式回传, 带符号累加. 输入构建器与推理服务由工厂按模型种类配套产出,
// 构造时即完成 Prepare, 之后每步 Eval 只跑前向.

#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

#include "calculator/term.h"
#include "infer/infer.h"

class MlFragTerm : public EnergyTerm {
  public:
    MlFragTerm(std::unique_ptr<ModelInputBuilder> builder_in,
               std::unique_ptr<Inferencer> inferencer_in)
        : builder(std::move(builder_in)), inferencer(std::move(inferencer_in)) {
        // 结构组成不再变, 让推理服务按这份输入建缓存与缓冲
        inferencer->Prepare(builder->input);
    }

    auto Eval(const double *positions, bool want_forces, double *acc)
        -> double override {

            // 更新缓存中的坐标并推理
        builder->Update(positions);
        const ModelOutput out = inferencer->Forward(builder->input);

        double energy = 0.0;
        for (std::size_t s = 0; s < builder->mfrags.size(); ++s) {
            const auto &mfrag = builder->mfrags[s];
            const double factor = mfrag.sign;

            energy += factor * out.energy[s];
            if (!want_forces) { continue; }

            const double *f = out.forces.data() + 3 * mfrag.atom_begin;
            for (std::size_t a = 0; a < mfrag.atoms.size(); ++a) {
                AddVec3(acc, mfrag.atoms[a], factor * f[3 * a],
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

                const double rinv = 1.0 / r;
                const double ux = dx * rinv;
                const double uy = dy * rinv;
                const double uz = dz * rinv;
                const double *fh = f + 3 * cap.local;
                const double fx = factor * fh[0];
                const double fy = factor * fh[1];
                const double fz = factor * fh[2];
                const double udot = ux * fx + uy * fy + uz * fz;
                const double scale = cap.length * rinv;
                const double tx = scale * (fx - ux * udot);
                const double ty = scale * (fy - uy * udot);
                const double tz = scale * (fz - uz * udot);
                AddVec3(acc, cap.con, tx, ty, tz);
                AddVec3(acc, cap.root, fx - tx, fy - ty, fz - tz);
            }
        }
        return energy;
    }

    [[nodiscard]] auto r_max() const -> double { return inferencer->r_max; }
    [[nodiscard]] auto model_atoms() const -> std::size_t {
        return builder->input.z.size();
    }

  private:
    std::unique_ptr<ModelInputBuilder> builder;
    std::unique_ptr<Inferencer> inferencer;
};

#endif // FRAGCALCULATOR_ML_TERM_H_
