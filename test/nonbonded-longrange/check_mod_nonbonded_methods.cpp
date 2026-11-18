// ModNonbonded 按 NonbondedMethod 选择计算形式的对照测试（Full = Solute）。
//
// 做法：NonbondedForce 无 exception，pair 列表取全部 i<j，
// 此时 ModNonbonded（force group 1）应等于 OpenMM 原生 NonbondedForce（group
// 0）。 截断、切换函数与 reaction field 参数只写在 NonbondedForce 中，
// ModNonbonded 必须自行读出。
//
// 用例（粒子间距 0.4–2 nm，覆盖切换区间与截断外）：
//   NoCutoff、CutoffNonPeriodic/CutoffPeriodic（reaction
//   field，含/不含切换函数）、 PME（只比较 LJ：原生 PME
//   的库仑含倒空间与周期像，与原子对不可比）
// 每个用例先在 Reference 上与原生对照；CUDA 可用时再以 Reference 的
// ModNonbonded 为基准对照 CUDA（double 判定，mixed 仅作参考），PME 用例此时
// 保留电荷，检验 CUDA 的完整库仑分支。
//
// 编译运行见同目录 run.sh。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <openmm/Context.h>
#include <openmm/NonbondedForce.h>
#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/State.h>
#include <openmm/System.h>
#include <openmm/VerletIntegrator.h>

#include "ModNonbonded.h"
#include "platforms/cuda/CudaModifyLoader.h"

extern "C" void registerReferenceModifyKernelFactories();

using namespace OpenMM;

namespace {
constexpr int num_particles = 12;
constexpr double box = 6.0;

struct Case {
    const char *name;
    NonbondedForce::NonbondedMethod method;
    bool use_switch;
    bool charges; // 原生对照时是否保留电荷
};

struct Result {
    double energy{0.0};
    std::vector<Vec3> forces;
};

auto BuildNonbonded(const Case &c, bool charges) -> NonbondedForce * {
    auto *nb = new NonbondedForce();
    nb->setNonbondedMethod(c.method);
    nb->setCutoffDistance(0.9);
    nb->setReactionFieldDielectric(78.3);
    nb->setUseDispersionCorrection(false);
    if (c.use_switch) {
        nb->setUseSwitchingFunction(true);
        nb->setSwitchingDistance(0.75);
    }
    for (int i = 0; i < num_particles; ++i) {
        const auto x = static_cast<double>(i);
        const double q = charges ? (i % 2 ? -0.4 : 0.5) + 0.03 * x : 0.0;
        nb->addParticle(q, 0.30 + 0.01 * x, 0.4 + 0.05 * x);
    }
    return nb;
}

auto BuildSystem(const Case &c, bool charges) -> std::unique_ptr<System> {
    auto s = std::make_unique<System>();
    s->setDefaultPeriodicBoxVectors({box, 0, 0}, {0, box, 0}, {0, 0, box});
    for (int i = 0; i < num_particles; ++i) s->addParticle(12.0);
    s->addForce(BuildNonbonded(c, charges));
    return s;
}

// 3x2x2 网格加扰动：间距约 0.45–1.9 nm
auto MakePositions() -> std::vector<Vec3> {
    std::vector<Vec3> pos;
    for (int i = 0; i < num_particles; ++i) {
        const auto x = static_cast<double>(i);
        pos.emplace_back(2.0 + 0.55 * (i % 3) + 0.04 * std::sin(1.3 * x),
                         2.0 + 0.6 * ((i / 3) % 2) + 0.05 * std::cos(0.7 * x),
                         2.0 + 0.65 * (i / 6) + 0.03 * std::sin(2.1 * x));
    }
    return pos;
}

auto Evaluate(const Case &c, bool charges, const std::string &platform,
              const std::map<std::string, std::string> &properties)
    -> std::pair<Result, Result> {
    auto full = BuildSystem(c, charges);
    std::vector<int> map(num_particles), nb_i, nb_j;
    for (int i = 0; i < num_particles; ++i) {
        map[i] = i;
        for (int j = i + 1; j < num_particles; ++j) {
            nb_i.push_back(i);
            nb_j.push_back(j);
        }
    }
    auto *mod = new Modify::ModNonbonded();
    mod->setSoluteToFull(map);
    mod->setNonbondedI(nb_i);
    mod->setNonbondedJ(nb_j);
    mod->setSoluteSystem(BuildSystem(c, charges));
    mod->setForceGroup(1);
    full->addForce(mod);

    VerletIntegrator integ(0.001);
    Context ctx(*full, integ, Platform::getPlatformByName(platform),
                properties);
    ctx.setPositions(MakePositions());
    const auto get = [&](int group) {
        auto st =
            ctx.getState(State::Energy | State::Forces, false, 1 << group);
        return Result{.energy = st.getPotentialEnergy(),
                      .forces = st.getForces()};
    };
    return {get(0), get(1)};
}

auto Report(const char *name, const char *label, const Result &ref,
            const Result &got, double tol, bool relative, bool informational)
    -> int {
    double ferr = 0.0, fmax = 0.0;
    for (int i = 0; i < num_particles; ++i) {
        const auto d = got.forces[i] - ref.forces[i];
        ferr = std::max(ferr, std::sqrt(d.dot(d)));
        fmax = std::max(fmax, std::sqrt(ref.forces[i].dot(ref.forces[i])));
    }
    const double eerr = std::fabs(got.energy - ref.energy);
    const bool ok = relative
                        ? eerr / std::max(1.0, std::fabs(ref.energy)) < tol &&
                              ferr / std::max(1.0, fmax) < tol
                        : eerr < tol && ferr < tol;
    std::printf("%-28s %-15s E_ref=% .12e  E=% .12e  |dE|=%.3e  "
                "max|dF|=%.3e (max|F|=%.3e)  %s\n",
                name, label, ref.energy, got.energy, eerr, ferr, fmax,
                ok ? "PASS" : (informational ? "INFO" : "FAIL"));
    return ok || informational ? 0 : 1;
}
} // namespace

auto main() -> int {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Platform::loadPluginsFromDirectory(Platform::getDefaultPluginsDirectory());
    registerReferenceModifyKernelFactories();
    bool has_cuda = false;
    for (int i = 0; i < Platform::getNumPlatforms(); ++i)
        has_cuda |= Platform::getPlatform(i).getName() == "CUDA";
    has_cuda = has_cuda && std::getenv("SKIP_CUDA") == nullptr;
    if (has_cuda) {
        RegisterCudaModifyKernels();
    } else {
        std::printf("CUDA platform unavailable: Reference only\n");
    }

    using NB = NonbondedForce;
    const Case cases[] = {
        {"NoCutoff", NB::NoCutoff, false, true},
        {"CutoffNonPeriodic", NB::CutoffNonPeriodic, false, true},
        {"CutoffNonPeriodic+switch", NB::CutoffNonPeriodic, true, true},
        {"CutoffPeriodic+switch", NB::CutoffPeriodic, true, true},
        {"PME (LJ only)", NB::PME, false, false},
        {"PME+switch (LJ only)", NB::PME, true, false},
    };

    int failed = 0;
    for (const auto &c : cases) {
        try {
            const auto [native, mod] = Evaluate(c, c.charges, "Reference", {});
            failed +=
                Report(c.name, "Reference", native, mod, 1e-8, false, false);
            if (!has_cuda) continue;
            // CUDA 以 Reference 的 ModNonbonded 为基准，始终保留电荷
            const auto baseline = Evaluate(c, true, "Reference", {}).second;
            const struct {
                const char *precision;
                const char *label;
                double tol;
                bool informational;
            } precisions[] = {{"double", "CUDA/double", 1e-9, false},
                              {"mixed", "CUDA/mixed", 1e-5, true}};
            for (const auto &p : precisions) {
                const auto cuda =
                    Evaluate(c, true, "CUDA", {{"Precision", p.precision}})
                        .second;
                failed += Report(c.name, p.label, baseline, cuda, p.tol, true,
                                 p.informational);
            }
        } catch (const std::exception &e) {
            std::printf("%-28s EXCEPTION: %s\n", c.name, e.what());
            failed += 1;
        }
    }

    // exception 对不能按组合规则计算，初始化即报错
    {
        const Case c{"exception pair", NB::NoCutoff, false, true};
        auto full = BuildSystem(c, true);
        auto solute = BuildSystem(c, true);
        dynamic_cast<NonbondedForce &>(solute->getForce(0))
            .addException(0, 1, 0.0, 1.0, 0.0);
        auto *mod = new Modify::ModNonbonded();
        std::vector<int> map(num_particles);
        for (int i = 0; i < num_particles; ++i) map[i] = i;
        mod->setSoluteToFull(map);
        mod->setNonbondedI({0});
        mod->setNonbondedJ({1});
        mod->setSoluteSystem(std::move(solute));
        full->addForce(mod);
        bool rejected = false;
        try {
            VerletIntegrator integ(0.001);
            Context ctx(*full, integ, Platform::getPlatformByName("Reference"));
        } catch (const OpenMMException &e) {
            rejected =
                std::string(e.what()).find("exception") != std::string::npos;
        }
        std::printf("%-28s %-15s %s\n", c.name, "Reference",
                    rejected ? "PASS" : "FAIL");
        failed += rejected ? 0 : 1;
    }

    std::printf("%s\n", failed ? "SOME FAILED" : "ALL PASSED");
    return failed;
}
