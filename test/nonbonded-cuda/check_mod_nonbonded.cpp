// ModNonbonded / ModMM 在 CUDA 平台上的周期像对照测试。
//
// 背景：CUDA 平台重排原子时会把每个分子单独平移回盒内，posq 与真实坐标相差
// posCellOffsets 个盒向量（ComputeContext::reorderAtomsImpl）。溶质跨越多个
// 分子时，直接读 posq 会让分子间距离差一个盒向量。
//
// 体系：两个各含 3 个原子、由 HarmonicBondForce 连成的溶质分子 A、B，外加若干
// 单原子溶剂；full System 使用 PME，触发带周期平移的原子重排。
//   - ModNonbonded（group 1）：A–B 之间的非键对，溶质 NonbondedForce 为
//   NoCutoff
//   - ModMM（group 2）：溶质 Context（Reference，NoCutoff）的能量取负，
//     其坐标经 CudaTransferKernels::gather 收集
// 用例：
//   1. A 跨越盒边界：创建 Context 时的首次重排即产生非零平移
//   2. 再次 setPositions：posCellOffsets 被清零但不重排、不触发重排监听
//   3. CUDA 上积分 300 步后（积分器内重排），取其坐标在 Reference 上重算
// 以 Reference 平台的结果为基准，按相对误差判定；mixed 仅作参考。
//
// 编译运行见同目录 run.sh。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <openmm/Context.h>
#include <openmm/HarmonicBondForce.h>
#include <openmm/NonbondedForce.h>
#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/State.h>
#include <openmm/System.h>
#include <openmm/VerletIntegrator.h>

#include "ModMM.h"
#include "ModNonbonded.h"
#include "platforms/cuda/CudaModifyLoader.h"

extern "C" void registerReferenceModifyKernelFactories();

using namespace OpenMM;

namespace {
constexpr int num_solute = 6;
constexpr int num_solvent = 40;
constexpr double box = 3.0;

struct Particle {
    double charge;
    double sigma;
    double epsilon;
};

auto SoluteParticle(int i) -> Particle {
    const auto x = static_cast<double>(i);
    return {.charge = (i % 2 ? -0.4 : 0.5) + 0.03 * x,
            .sigma = 0.30 + 0.01 * x,
            .epsilon = 0.4 + 0.05 * x};
}

// 溶质 System：只含 NoCutoff 的 NonbondedForce，无排除
auto BuildSolute() -> std::unique_ptr<System> {
    auto s = std::make_unique<System>();
    auto *nb = new NonbondedForce();
    nb->setNonbondedMethod(NonbondedForce::NoCutoff);
    for (int i = 0; i < num_solute; ++i) {
        s->addParticle(12.0);
        const auto p = SoluteParticle(i);
        nb->addParticle(p.charge, p.sigma, p.epsilon);
    }
    s->addForce(nb);
    return s;
}

struct FullSystem {
    std::unique_ptr<System> system;
    Modify::ModMM *mod_mm{nullptr};
};

auto BuildFull() -> FullSystem {
    auto s = std::make_unique<System>();
    s->setDefaultPeriodicBoxVectors({box, 0, 0}, {0, box, 0}, {0, 0, box});
    auto *bonds = new HarmonicBondForce();
    auto *nb = new NonbondedForce();
    nb->setNonbondedMethod(NonbondedForce::PME);
    nb->setCutoffDistance(0.9);
    for (int i = 0; i < num_solute; ++i) {
        s->addParticle(12.0);
        const auto p = SoluteParticle(i);
        nb->addParticle(p.charge, p.sigma, p.epsilon);
    }
    for (int i = 0; i < num_solvent; ++i) {
        s->addParticle(16.0);
        nb->addParticle(0.0, 0.3, 0.5);
    }
    // A = {0,1,2}，B = {3,4,5}：键把每组连成一个分子，分子内排除非键
    for (const int base : {0, 3}) {
        bonds->addBond(base, base + 1, 0.15, 1e4);
        bonds->addBond(base + 1, base + 2, 0.15, 1e4);
        nb->addException(base, base + 1, 0.0, 1.0, 0.0);
        nb->addException(base + 1, base + 2, 0.0, 1.0, 0.0);
        nb->addException(base, base + 2, 0.0, 1.0, 0.0);
    }
    s->addForce(bonds);
    s->addForce(nb);

    std::vector<int> map(num_solute), nb_i, nb_j;
    for (int i = 0; i < num_solute; ++i) map[i] = i;
    for (int i = 0; i < 3; ++i)
        for (int j = 3; j < 6; ++j) {
            nb_i.push_back(i);
            nb_j.push_back(j);
        }
    auto *mod_nb = new Modify::ModNonbonded();
    mod_nb->setSoluteToFull(map);
    mod_nb->setNonbondedI(nb_i);
    mod_nb->setNonbondedJ(nb_j);
    mod_nb->setSoluteSystem(BuildSolute());
    mod_nb->setCutoff(1.0);
    mod_nb->setForceGroup(1);
    s->addForce(mod_nb);

    // ModMM 的溶质 Context 固定在 Reference 上，只检验坐标收集
    static std::vector<std::unique_ptr<System>> solute_systems;
    static std::vector<std::unique_ptr<VerletIntegrator>> solute_integrators;
    solute_systems.push_back(BuildSolute());
    solute_integrators.push_back(std::make_unique<VerletIntegrator>(0.001));
    auto solute_context = std::make_shared<Context>(
        *solute_systems.back(), *solute_integrators.back(),
        Platform::getPlatformByName("Reference"));
    auto *mod_mm = new Modify::ModMM();
    mod_mm->setSoluteToFull(map);
    mod_mm->setSoluteContext(solute_context);
    mod_mm->setForceGroup(2);
    s->addForce(mod_mm);
    return {.system = std::move(s), .mod_mm = mod_mm};
}

auto MakePositions(double shift_a) -> std::vector<Vec3> {
    std::vector<Vec3> pos;
    // A 的中心在 x = shift_a 附近，B 在盒内
    for (int i = 0; i < 3; ++i)
        pos.emplace_back(shift_a + 0.12 * i, 1.0 + 0.05 * i, 1.5 - 0.04 * i);
    for (int i = 0; i < 3; ++i)
        pos.emplace_back(0.45 + 0.11 * i, 1.2 - 0.06 * i, 1.4 + 0.07 * i);
    for (int i = 0; i < num_solvent; ++i) {
        const auto x = static_cast<double>(i);
        pos.emplace_back(std::fmod(0.37 * x + 0.2, box),
                         std::fmod(0.71 * x + 0.5, box),
                         std::fmod(1.13 * x + 0.9, box));
    }
    return pos;
}

struct Result {
    double energy{0.0};
    std::vector<Vec3> forces;
};

auto Evaluate(Context &c, int group) -> Result {
    auto st = c.getState(State::Energy | State::Forces, false, 1 << group);
    return {.energy = st.getPotentialEnergy(), .forces = st.getForces()};
}

auto Report(const char *name, const std::string &platform, const Result &ref,
            const Result &got, double rel_tol, bool informational) -> int {
    double ferr = 0.0, fmax = 0.0;
    for (int i = 0; i < num_solute; ++i) {
        const auto d = got.forces[i] - ref.forces[i];
        ferr = std::max(ferr, std::sqrt(d.dot(d)));
        fmax = std::max(fmax, std::sqrt(ref.forces[i].dot(ref.forces[i])));
    }
    const double eerr = std::fabs(got.energy - ref.energy);
    const double erel = eerr / std::max(1.0, std::fabs(ref.energy));
    const double frel = ferr / std::max(1.0, fmax);
    const bool ok = erel < rel_tol && frel < rel_tol;
    std::printf("%-28s %-11s E_ref=% .12e  E=% .12e  |dE|=%.3e  "
                "max|dF|=%.3e (max|F|=%.3e)  %s\n",
                name, platform.c_str(), ref.energy, got.energy, eerr, ferr,
                fmax, ok ? "PASS" : (informational ? "INFO" : "FAIL"));
    return ok || informational ? 0 : 1;
}

auto EvaluateReference(const std::vector<Vec3> &pos, int group) -> Result {
    auto full = BuildFull();
    VerletIntegrator integ(0.001);
    Context ctx(*full.system, integ, Platform::getPlatformByName("Reference"));
    ctx.setPositions(pos);
    return Evaluate(ctx, group);
}

auto RunCuda(const std::string &precision, double rel_tol, bool informational)
    -> int {
    const std::string label = "CUDA/" + precision;
    int failed = 0;
    auto full = BuildFull();
    VerletIntegrator integ(0.0005);
    // 只用 bonds + PME 积分：ModMM 的溶质能量没有分子内排除，量级过大
    integ.setIntegrationForceGroups(1 << 0);
    Context ctx(*full.system, integ, Platform::getPlatformByName("CUDA"),
                {{"Precision", precision}});

    const struct {
        const char *name;
        int group;
    } forces[] = {{"ModNonbonded", 1}, {"ModMM", 2}};

    // 1. A 跨越盒边界（中心 x < 0，被平移 +box）
    const auto pos1 = MakePositions(-0.25);
    ctx.setPositions(pos1);
    for (const auto &f : forces) {
        const std::string name = std::string("straddle ") + f.name;
        failed += Report(name.c_str(), label, EvaluateReference(pos1, f.group),
                         Evaluate(ctx, f.group), rel_tol, informational);
    }

    // 2. 再次 setPositions：posCellOffsets 清零，但距上次重排不足 250 步，
    //    reorderAtoms 直接返回，重排监听不会被调用
    const auto pos2 = MakePositions(2.85);
    ctx.setPositions(pos2);
    for (const auto &f : forces) {
        const std::string name = std::string("setPositions ") + f.name;
        failed += Report(name.c_str(), label, EvaluateReference(pos2, f.group),
                         Evaluate(ctx, f.group), rel_tol, informational);
    }

    // 3. 积分 300 步，期间积分器至少重排一次；以 CUDA 坐标在 Reference 上重算
    ctx.setVelocitiesToTemperature(300.0, 1);
    integ.step(300);
    const auto pos3 = ctx.getState(State::Positions).getPositions();
    for (const auto &f : forces) {
        const std::string name = std::string("after 300 steps ") + f.name;
        failed += Report(name.c_str(), label, EvaluateReference(pos3, f.group),
                         Evaluate(ctx, f.group), rel_tol, informational);
    }
    return failed;
}
} // namespace

auto main() -> int {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Platform::loadPluginsFromDirectory(Platform::getDefaultPluginsDirectory());
    registerReferenceModifyKernelFactories();
    RegisterCudaModifyKernels();
    int failed = 0;
    try {
        failed += RunCuda("double", 1e-9, false);
        failed += RunCuda("mixed", 1e-5, true);
    } catch (const std::exception &e) {
        std::printf("EXCEPTION: %s\n", e.what());
        failed += 1;
    }
    std::printf("%s\n", failed ? "SOME FAILED" : "ALL PASSED");
    return failed;
}
