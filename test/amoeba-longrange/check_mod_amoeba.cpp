// ModAmoeba LongRange 与 OpenMM 原生 AMOEBA 的对照测试（Full = Nucleic）。
//
// 做法：清空 multipole covalent map，NoCutoff，pair 列表取全部 i<j，
// 此时 LongRange（force group 1）应等于 OpenMM 原生 AMOEBA（group 0）。
//
// 用例：
//   1. 两粒子 NoAxisType：检查 multipole pair 公式本身
//   2. 6 粒子覆盖全部坐标轴类型（含 vdW 缩减位点），及其镜像构型（ZThenX 手性）
//   3. run01 的 252 个溶质原子：multipole only / vdW only
//
// 注意：
//   - AmoebaVdwForce::setParticleExclusions 是追加而非覆盖，无法清空 vdW 排除，
//     因此 vdW 用例将多极矩置零，并让 pair 列表跳过 OpenMM 的 vdW 排除。
//   - ZOnly 且无 x 轴原子时 OpenMM Reference 自身越界读取，该用例仅作参考。
//
// 编译运行见同目录 run.sh。
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/Context.h>
#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/State.h>
#include <openmm/System.h>
#include <openmm/VerletIntegrator.h>
#include <openmm/serialization/XmlSerializer.h>

#include "ModAmoeba.h"

extern "C" void registerReferenceModifyKernelFactories();

using namespace OpenMM;

namespace {
auto FromXml(const std::string &xml) -> std::unique_ptr<System> {
    std::istringstream in(xml);
    return std::unique_ptr<System>(XmlSerializer::deserialize<System>(in));
}

auto Multipole(System &s) -> AmoebaMultipoleForce & {
    for (int i = 0; i < s.getNumForces(); ++i)
        if (auto *f = dynamic_cast<AmoebaMultipoleForce *>(&s.getForce(i)))
            return *f;
    throw OpenMMException("no multipole");
}
auto Vdw(System &s) -> AmoebaVdwForce & {
    for (int i = 0; i < s.getNumForces(); ++i)
        if (auto *f = dynamic_cast<AmoebaVdwForce *>(&s.getForce(i))) return *f;
    throw OpenMMException("no vdw");
}

// 只保留 AMOEBA multipole/vdW，NoCutoff，清空所有排除
void Sanitize(System &s, bool zero_vdw) {
    for (int i = s.getNumForces() - 1; i >= 0; --i) {
        auto &f = s.getForce(i);
        if (!dynamic_cast<AmoebaMultipoleForce *>(&f) &&
            !dynamic_cast<AmoebaVdwForce *>(&f))
            s.removeForce(i);
    }
    s.setDefaultPeriodicBoxVectors({10, 0, 0}, {0, 10, 0}, {0, 0, 10});
    auto &mp = Multipole(s);
    mp.setNonbondedMethod(AmoebaMultipoleForce::NoCutoff);
    mp.setPolarizationType(AmoebaMultipoleForce::Mutual);
    mp.setMutualInducedTargetEpsilon(1e-8);
    mp.setMutualInducedMaxIterations(500);
    for (int i = 0; i < mp.getNumMultipoles(); ++i)
        for (int t = 0; t < AmoebaMultipoleForce::CovalentEnd; ++t)
            mp.setCovalentMap(i, AmoebaMultipoleForce::CovalentType(t), {});
    auto &vdw = Vdw(s);
    vdw.setNonbondedMethod(AmoebaVdwForce::NoCutoff);
    vdw.setUseDispersionCorrection(false);
    if (zero_vdw) {
        for (int t = 0; t < vdw.getNumParticleTypes(); ++t) {
            double sig, eps;
            vdw.getParticleTypeParameters(t, sig, eps);
            vdw.setParticleTypeParameters(t, sig, 0.0);
        }
        for (int t = 0; t < vdw.getNumTypePairs(); ++t) {
            int a, b;
            double sig, eps;
            vdw.getTypePairParameters(t, a, b, sig, eps);
            vdw.setTypePairParameters(t, a, b, sig, 0.0);
        }
        for (int i = 0; i < vdw.getNumParticles(); ++i) {
            int parent, type;
            double sig, eps, red;
            bool alch;
            vdw.getParticleParameters(i, parent, sig, eps, red, alch, type);
            vdw.setParticleParameters(i, parent, sig, 0.0, red, alch, type);
        }
    }
}

struct Result {
    double energy;
    std::vector<Vec3> forces;
};

auto Evaluate(Context &c, int groups) -> Result {
    auto st = c.getState(State::Energy | State::Forces, false, groups);
    return {.energy = st.getPotentialEnergy(), .forces = st.getForces()};
}

// 返回 0 表示通过
using PairFilter = std::function<bool(int, int)>;

auto CompareImpl(const char *name, const std::string &xml,
                 const std::vector<Vec3> &pos, double tol,
                 const PairFilter &keep) -> int {
    auto full = FromXml(xml);
    auto solute = FromXml(xml);
    const int n = full->getNumParticles();

    std::vector<int> map(n), nb_i, nb_j;
    for (int i = 0; i < n; ++i) {
        map[i] = i;
        for (int j = i + 1; j < n; ++j) {
            if (keep && !keep(i, j)) continue;
            nb_i.push_back(i);
            nb_j.push_back(j);
        }
    }
    auto *mod = new Modify::ModAmoeba();
    mod->setSoluteToFull(map);
    mod->setNonbondedI(nb_i);
    mod->setNonbondedJ(nb_j);
    mod->setSoluteSystem(std::move(solute));
    mod->setCutoff(100.0);
    mod->setVdwCutoff(100.0);
    mod->setForceGroup(1);
    full->addForce(mod);

    VerletIntegrator integ(0.001);
    Context ctx(*full, integ, Platform::getPlatformByName("Reference"));
    mod->setFullContext(&ctx);
    ctx.setPositions(pos);

    const auto ref = Evaluate(ctx, 1 << 0);
    const auto lr = Evaluate(ctx, 1 << 1);
    double ferr = 0.0, fmax = 0.0;
    for (int i = 0; i < n; ++i) {
        ferr = std::max(
            ferr,
            (lr.forces[i] - ref.forces[i]).dot(lr.forces[i] - ref.forces[i]));
        fmax = std::max(fmax, ref.forces[i].dot(ref.forces[i]));
    }
    ferr = std::sqrt(ferr);
    if (n <= 10) {
        for (int i = 0; i < n; ++i) {
            const auto d = lr.forces[i] - ref.forces[i];
            std::printf("    atom %d |dF| = %.3e\n", i, std::sqrt(d.dot(d)));
        }
    }
    fmax = std::sqrt(fmax);
    const double eerr = std::fabs(lr.energy - ref.energy);
    const bool ok = eerr < tol && ferr < tol;
    std::printf("%-22s n=%4d  E_ref=% .12e  E_lr=% .12e  |dE|=%.3e  "
                "max|dF|=%.3e (max|F|=%.3e)  %s\n",
                name, n, ref.energy, lr.energy, eerr, ferr, fmax,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

auto Compare(const char *name, const std::string &xml,
             const std::vector<Vec3> &pos, double tol,
             const PairFilter &keep = {}) -> int {
    try {
        return CompareImpl(name, xml, pos, tol, keep);
    } catch (const std::exception &e) {
        std::printf("%-22s EXCEPTION: %s\n", name, e.what());
        return 1;
    }
}

auto BuildSmall(const std::vector<std::array<int, 4>> &frames,
                int axisymmetric = -1) -> System * {
    auto *s = new System();
    auto *mp = new AmoebaMultipoleForce();
    auto *vdw = new AmoebaVdwForce();
    const int n = static_cast<int>(frames.size());
    for (int i = 0; i < n; ++i) {
        const auto x = static_cast<double>(i);
        const auto &frame = frames[static_cast<std::size_t>(i)];
        s->addParticle(12.0);
        const double k = 0.1 * (x + 1.0);
        const double polarity = 0.0008 + 0.0002 * x;
        std::vector<double> dipole{0.010 * k, -0.006, 0.014 - 0.002 * x};
        // 对称、无迹
        std::vector<double> quad{0.0012,     0.0003 * k, -0.0002,
                                 0.0003 * k, -0.0005,    0.0004,
                                 -0.0002,    0.0004,     -0.0007};
        if (i == axisymmetric) { // 绕局部 z 轴对称
            dipole = {0.0, 0.0, 0.012};
            quad = {0.0004, 0, 0, 0, 0.0004, 0, 0, 0, -0.0008};
        }
        mp->addMultipole((i % 2 ? -0.25 : 0.3) + 0.01 * x, dipole, quad,
                         frame[0], frame[1], frame[2], frame[3], 0.39,
                         std::pow(polarity, 1.0 / 6.0), polarity);
        const int parent = i == 1 ? 0 : i;
        vdw->addParticle(parent, 0.35 + 0.01 * x, 0.4 + 0.05 * x,
                         i == 1 ? 0.91 : 0.0);
    }
    mp->setNonbondedMethod(AmoebaMultipoleForce::NoCutoff);
    vdw->setNonbondedMethod(AmoebaVdwForce::NoCutoff);
    s->addForce(mp);
    s->addForce(vdw);
    return s;
}

auto Xml(const System &s) -> std::string {
    std::ostringstream out;
    XmlSerializer::serialize<System>(&s, "System", out);
    return out.str();
}
} // namespace

auto main(int argc, char **argv) -> int {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Platform::loadPluginsFromDirectory(Platform::getDefaultPluginsDirectory());
    registerReferenceModifyKernelFactories();
    const std::string run01 = argc > 1 ? argv[1] : "";
    int failed = 0;

    // 1. 两粒子 NoAxisType
    {
        std::unique_ptr<System> s(
            BuildSmall({{5, -1, -1, -1}, {5, -1, -1, -1}}));
        Sanitize(*s, false);
        failed += Compare("pair (no axis)", Xml(*s),
                          {{0, 0, 0}, {0.2, 0.03, 0.04}}, 1e-8);
    }

    // 2. 覆盖全部 6 种坐标轴类型；粒子 1 带 vdW 缩减位点
    {
        using M = AmoebaMultipoleForce;
        std::unique_ptr<System> s(BuildSmall({
            {M::ZThenX, 1, 2, 3}, // 带手性检查
            {M::Bisector, 0, 2, -1},
            {M::ZBisect, 0, 3, 4},
            {M::ThreeFold, 0, 1, 4},
            {M::ZOnly, 2, 0, -1}, // 给定 x 原子：OpenMM 用它做扭矩映射
            {M::NoAxisType, -1, -1, -1},
        }));
        Sanitize(*s, false);
        const std::vector<Vec3> pos = {
            {0.00, 0.00, 0.00},  {0.11, 0.02, -0.03}, {-0.04, 0.12, 0.05},
            {0.03, -0.05, 0.13}, {-0.15, 0.08, 0.20}, {0.35, 0.30, -0.25}};
        failed += Compare("frames (all axes)", Xml(*s), pos, 1e-8);
        // 镜像构型，触发 ZThenX 手性翻转
        std::vector<Vec3> mirrored = pos;
        for (auto &p : mirrored) p[2] = -p[2];
        failed += Compare("frames (mirrored)", Xml(*s), mirrored, 1e-8);

        // ZOnly 无 x 原子：OpenMM Reference 自身越界读取，仅作参考，不计入失败
        std::unique_ptr<System> z(BuildSmall(
            {
                {M::ZThenX, 1, 2, 3},
                {M::Bisector, 0, 2, -1},
                {M::ZBisect, 0, 3, 4},
                {M::ThreeFold, 0, 1, 4},
                {M::ZOnly, 2, -1, -1},
                {M::NoAxisType, -1, -1, -1},
            },
            4));
        Sanitize(*z, false);
        Compare("[info] zonly no x-atom", Xml(*z), pos, 1e-8);
    }

    // 3. run01 前 252 个原子
    if (!run01.empty()) {
        std::ifstream sys_in(run01 + "/inucleic.xml");
        std::unique_ptr<System> s(XmlSerializer::deserialize<System>(sys_in));
        std::ifstream st_in(run01 + "/istate.xml");
        std::unique_ptr<State> st(XmlSerializer::deserialize<State>(st_in));
        const auto &all = st->getPositions();
        const std::vector<Vec3> pos(all.begin(),
                                    all.begin() + s->getNumParticles());
        const std::string original = Xml(*s);
        {
            auto t = FromXml(original);
            Sanitize(*t, true);
            failed += Compare("run01 multipole only", Xml(*t), pos, 1e-8);
        }
        {
            // vdW 排除无法清空（setParticleExclusions 是追加），
            // 因此把多极矩置零，pair 列表跳过 OpenMM 的 vdW 排除
            auto t = FromXml(original);
            Sanitize(*t, false);
            auto &mp = Multipole(*t);
            for (int i = 0; i < mp.getNumMultipoles(); ++i) {
                double q, thole, damp, pol;
                std::vector<double> d, qq;
                int ax, az, axx, ay;
                mp.getMultipoleParameters(i, q, d, qq, ax, az, axx, ay, thole,
                                          damp, pol);
                mp.setMultipoleParameters(i, 0.0, std::vector<double>(3, 0.0),
                                          std::vector<double>(9, 0.0), ax, az,
                                          axx, ay, thole, damp, 0.0);
            }
            auto &vdw = Vdw(*t);
            std::vector<std::set<int>> excl(vdw.getNumParticles());
            for (int i = 0; i < vdw.getNumParticles(); ++i) {
                std::vector<int> e;
                vdw.getParticleExclusions(i, e);
                for (const int j : e) {
                    excl[i].insert(j);
                    excl[j].insert(i);
                }
            }
            failed += Compare("run01 vdW only", Xml(*t), pos, 1e-8,
                              [&](int i, int j) { return !excl[i].count(j); });
        }
    }
    std::printf("%s\n", failed ? "SOME FAILED" : "ALL PASSED");
    return failed;
}
