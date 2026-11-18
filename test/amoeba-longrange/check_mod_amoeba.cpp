// ModAmoeba LongRange 与 OpenMM 原生 AMOEBA 的对照测试（Full = Nucleic）。
//
// 做法：清空 multipole covalent map，NoCutoff，pair 列表取全部 i<j，
// 此时 LongRange（force group 1）应等于 OpenMM 原生 AMOEBA（group 0）。
//
// 用例：
//   1. 两粒子 NoAxisType：检查 multipole pair 公式本身
//   2. 6 粒子覆盖全部坐标轴类型（含 vdW 缩减位点），及其镜像构型（ZThenX 手性）
//   3. run01 的 252 个溶质原子：multipole only / vdW only，vdW 另覆盖 taper
//      截断与 LennardJones 势函数（ModAmoeba 从 AmoebaVdwForce 读出）
// 每个用例先在 Reference 上与 OpenMM 原生 AMOEBA 对照，再在 CUDA（double，
// mixed 仅作参考）上与 Reference 平台的 ModAmoeba 结果对照：OpenMM 原生 CUDA
// AMOEBA 与原生 Reference 自身就相差 ~1e-7（相对），不适合作 CUDA 的基准，
// 其差异只作为 dE_native 输出。CUDA 用例按相对误差判定，并额外检查一次全部
// force group 同时求值（ModAmoeba 读取诱导偶极时不得递归）。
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
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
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
#include "platforms/cuda/CudaModifyLoader.h"

extern "C" void registerReferenceModifyKernelFactories();

using namespace OpenMM;

namespace {
struct PlatformCase {
    std::string name;
    std::map<std::string, std::string> properties;
    // 0：按绝对误差 tol 判定；否则按相对误差判定
    double rel_tol{0.0};
    bool informational{false};
};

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
    double energy{0.0};
    std::vector<Vec3> forces;
};

auto Evaluate(Context &c, int groups) -> Result {
    auto st = c.getState(State::Energy | State::Forces, false, groups);
    return {.energy = st.getPotentialEnergy(), .forces = st.getForces()};
}

// 返回 0 表示通过
using PairFilter = std::function<bool(int, int)>;

// baseline 为空时与同平台的 OpenMM 原生 AMOEBA 对照，并输出本平台的
// ModAmoeba 结果；否则与 baseline（Reference 平台的 ModAmoeba）对照
auto CompareImpl(const char *name, const std::string &xml,
                 const std::vector<Vec3> &pos, double tol,
                 const PairFilter &keep, const PlatformCase &platform,
                 Result &baseline, bool native_check) -> int {
    auto full = FromXml(xml);
    auto solute = FromXml(xml);
    const int n = full->getNumParticles();
    // XML 不保存 useDispersionCorrection，反序列化后恢复为默认的 true；
    // 色散校正是与坐标无关的整体项，不属于原子对，对照时关闭
    Vdw(*full).setUseDispersionCorrection(false);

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
    mod->setForceGroup(1);
    full->addForce(mod);

    VerletIntegrator integ(0.001);
    Context ctx(*full, integ, Platform::getPlatformByName(platform.name),
                platform.properties);
    ctx.setPositions(pos);

    const auto native = Evaluate(ctx, 1 << 0);
    const auto lr = Evaluate(ctx, 1 << 1);
    const bool against_native = baseline.forces.empty();
    const auto &ref = against_native ? native : baseline;
    const double native_err = std::fabs(native.energy - lr.energy);
    if (against_native) baseline = lr;
    double ferr = 0.0, fmax = 0.0;
    for (int i = 0; i < n; ++i) {
        ferr = std::max(
            ferr,
            (lr.forces[i] - ref.forces[i]).dot(lr.forces[i] - ref.forces[i]));
        fmax = std::max(fmax, ref.forces[i].dot(ref.forces[i]));
    }
    ferr = std::sqrt(ferr);
    if (n <= 10 && platform.rel_tol == 0.0) {
        for (int i = 0; i < n; ++i) {
            const auto d = lr.forces[i] - ref.forces[i];
            std::printf("    atom %d |dF| = %.3e\n", i, std::sqrt(d.dot(d)));
        }
    }
    fmax = std::sqrt(fmax);
    const double eerr = std::fabs(lr.energy - ref.energy);
    bool ok;
    if (!native_check && against_native) {
        ok = true; // 原生 AMOEBA 为 PME，与 ModAmoeba 不可比，仅产生 baseline
    } else if (platform.rel_tol == 0.0) {
        ok = eerr < tol && ferr < tol;
    } else {
        const double erel = eerr / std::max(1.0, std::fabs(ref.energy));
        const double frel = ferr / std::max(1.0, fmax);
        ok = erel < platform.rel_tol && frel < platform.rel_tol;
    }

    // 全部 force group 一次求值：AmoebaMultipoleForce 先于 ModAmoeba 执行，
    // ModAmoeba 读取诱导偶极时不得触发递归求值
    if (platform.rel_tol != 0.0) {
        std::vector<Vec3> shifted = pos;
        for (auto &p : shifted) p += Vec3(1e-4, -2e-4, 3e-4);
        ctx.setPositions(shifted);
        const double e_all = Evaluate(ctx, (1 << 0) | (1 << 1)).energy;
        const double e_sum =
            Evaluate(ctx, 1 << 0).energy + Evaluate(ctx, 1 << 1).energy;
        const double rel =
            std::fabs(e_all - e_sum) / std::max(1.0, std::fabs(e_sum));
        if (rel >= platform.rel_tol) {
            std::printf("    all-groups energy mismatch: %.12e vs %.12e\n",
                        e_all, e_sum);
            ok = false;
        }

        // 新坐标下只求 ModAmoeba 的 group：诱导偶极已过期，getInducedDipoles
        // 会递归调用 calcForcesAndEnergy 并清空力缓冲，必须报错而不是给出
        // 错误的结果
        for (auto &p : shifted) p += Vec3(-2e-4, 1e-4, 1e-4);
        ctx.setPositions(shifted);
        bool rejected = false;
        try {
            Evaluate(ctx, 1 << 1);
        } catch (const OpenMMException &e) {
            rejected =
                std::string(e.what()).find("re-entered") != std::string::npos;
        }
        if (!rejected) {
            std::printf("    stale induced dipoles were not rejected\n");
            ok = false;
        }
    }

    const std::string label =
        platform.name + (platform.properties.empty()
                             ? ""
                             : "/" + platform.properties.at("Precision"));
    std::printf("%-22s %-11s n=%4d  E_ref=% .12e  E_lr=% .12e  |dE|=%.3e  "
                "max|dF|=%.3e (max|F|=%.3e)",
                name, label.c_str(), n, ref.energy, lr.energy, eerr, ferr,
                fmax);
    if (!against_native) std::printf("  |dE_native|=%.3e", native_err);
    std::printf("  %s\n",
                ok ? "PASS" : (platform.informational ? "INFO" : "FAIL"));
    return ok || platform.informational ? 0 : 1;
}

std::vector<PlatformCase> platforms;

auto Compare(const char *name, const std::string &xml,
             const std::vector<Vec3> &pos, double tol,
             const PairFilter &keep = {}, bool native_check = true) -> int {
    int failed = 0;
    Result baseline;
    for (const auto &platform : platforms) {
        try {
            failed += CompareImpl(name, xml, pos, tol, keep, platform, baseline,
                                  native_check);
        } catch (const std::exception &e) {
            std::printf("%-22s %-11s EXCEPTION: %s\n", name,
                        platform.name.c_str(), e.what());
            failed += platform.informational ? 0 : 1;
        }
    }
    return failed;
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
    platforms.push_back({.name = "Reference"});
    bool has_cuda = false;
    for (int i = 0; i < Platform::getNumPlatforms(); ++i)
        has_cuda |= Platform::getPlatform(i).getName() == "CUDA";
    if (has_cuda && std::getenv("SKIP_CUDA") == nullptr) {
        RegisterCudaModifyKernels();
        platforms.push_back({.name = "CUDA",
                             .properties = {{"Precision", "double"}},
                             .rel_tol = 1e-7});
        platforms.push_back({.name = "CUDA",
                             .properties = {{"Precision", "mixed"}},
                             .rel_tol = 1e-4,
                             .informational = true});
    } else {
        std::printf("CUDA platform unavailable: Reference only\n");
    }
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

        // 周期体系：粒子间无键，CUDA 重排时会把每个粒子单独平移回盒内，
        // ModAmoeba 须扣除 posCellOffsets 得到非周期坐标。
        // 原生 AMOEBA 为 PME，只用 Reference 的 ModAmoeba 作 baseline；
        // 两平台 PME 的诱导偶极精度不同，置极化率为零以只检验坐标处理
        std::unique_ptr<System> p(BuildSmall({
            {M::ZThenX, 1, 2, 3},
            {M::Bisector, 0, 2, -1},
            {M::ZBisect, 0, 3, 4},
            {M::ThreeFold, 0, 1, 4},
            {M::ZOnly, 2, 0, -1},
            {M::NoAxisType, -1, -1, -1},
        }));
        Sanitize(*p, false);
        p->setDefaultPeriodicBoxVectors({2, 0, 0}, {0, 2, 0}, {0, 0, 2});
        Multipole(*p).setNonbondedMethod(AmoebaMultipoleForce::PME);
        Multipole(*p).setCutoffDistance(0.7);
        for (int i = 0; i < Multipole(*p).getNumMultipoles(); ++i) {
            double q, thole, damp, pol;
            std::vector<double> d, qq;
            int ax, az, axx, ay;
            Multipole(*p).getMultipoleParameters(i, q, d, qq, ax, az, axx, ay,
                                                 thole, damp, pol);
            Multipole(*p).setMultipoleParameters(i, q, d, qq, ax, az, axx, ay,
                                                 thole, damp, 0.0);
        }
        std::vector<Vec3> straddle = pos;
        for (auto &q : straddle) q += Vec3(1.95, -0.05, 1.98);
        failed +=
            Compare("frames (periodic)", Xml(*p), straddle, 1e-8, {}, false);
    }

    // 坐标轴原子非法（ZThenX 缺 x 原子）时初始化即报错；full System 保持合法，
    // 只检验 ModAmoeba 自身对 solute 参数的校验
    {
        using M = AmoebaMultipoleForce;
        std::unique_ptr<System> s(
            BuildSmall({{M::ZOnly, 1, -1, -1}, {M::NoAxisType, -1, -1, -1}}));
        Sanitize(*s, false);
        const std::string xml = Xml(*s);
        for (const auto &platform : platforms) {
            auto full = FromXml(xml);
            auto solute = FromXml(xml);
            auto &mp = Multipole(*solute);
            double q, thole, damp, pol;
            std::vector<double> d, qq;
            int ax, az, axx, ay;
            mp.getMultipoleParameters(0, q, d, qq, ax, az, axx, ay, thole, damp,
                                      pol);
            mp.setMultipoleParameters(0, q, d, qq, M::ZThenX, az, -1, ay, thole,
                                      damp, pol);
            auto *mod = new Modify::ModAmoeba();
            mod->setSoluteToFull({0, 1});
            mod->setNonbondedI({0});
            mod->setNonbondedJ({1});
            mod->setSoluteSystem(std::move(solute));
            full->addForce(mod);
            bool rejected = false;
            try {
                VerletIntegrator integ(0.001);
                Context ctx(*full, integ,
                            Platform::getPlatformByName(platform.name),
                            platform.properties);
            } catch (const OpenMMException &e) {
                rejected = std::string(e.what()).find("x-axis atom") !=
                           std::string::npos;
            }
            const std::string label =
                platform.name +
                (platform.properties.empty()
                     ? ""
                     : "/" + platform.properties.at("Precision"));
            std::printf("%-22s %-11s %s\n", "invalid axis atom", label.c_str(),
                        rejected ? "PASS" : "FAIL");
            failed += rejected ? 0 : 1;
        }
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
        // vdW 排除无法清空（setParticleExclusions 是追加），
        // 因此把多极矩置零，pair 列表跳过 OpenMM 的 vdW 排除。
        // configure 设置 vdW 的势函数与截断方式，ModAmoeba 应从 Force 读出
        const auto vdw_only =
            [&](const char *name,
                const std::function<void(AmoebaVdwForce &)> &configure) {
                auto t = FromXml(original);
                Sanitize(*t, false);
                auto &mp = Multipole(*t);
                for (int i = 0; i < mp.getNumMultipoles(); ++i) {
                    double q, thole, damp, pol;
                    std::vector<double> d, qq;
                    int ax, az, axx, ay;
                    mp.getMultipoleParameters(i, q, d, qq, ax, az, axx, ay,
                                              thole, damp, pol);
                    mp.setMultipoleParameters(i, 0.0,
                                              std::vector<double>(3, 0.0),
                                              std::vector<double>(9, 0.0), ax,
                                              az, axx, ay, thole, damp, 0.0);
                }
                auto &vdw = Vdw(*t);
                configure(vdw);
                std::vector<std::set<int>> excl(vdw.getNumParticles());
                for (int i = 0; i < vdw.getNumParticles(); ++i) {
                    std::vector<int> e;
                    vdw.getParticleExclusions(i, e);
                    for (const int j : e) {
                        excl[i].insert(j);
                        excl[j].insert(i);
                    }
                }
                return Compare(name, Xml(*t), pos, 1e-8,
                               [&](int i, int j) { return !excl[i].count(j); });
            };
        failed += vdw_only("run01 vdW only", [](AmoebaVdwForce &) {});
        // 截断 0.9 nm：溶质跨度 > 0.9 nm，覆盖 taper 区间 [0.81, 0.9]
        // 与截断外的对； 盒子 10 nm，最小镜像即原坐标。 OpenMM Reference
        // 按原子坐标建邻居表、按缩减位点算能量，原生 CUDA 与 ModAmoeba
        // 都按缩减位点截断；两者只在截断附近、带缩减位点的对上不同，
        // 因此判定用例去掉缩减位点，带缩减位点的用例仅作参考（CUDA 行的
        // dE_native 检验与原生 CUDA 一致）
        const auto taper = [](AmoebaVdwForce &vdw, bool reduce) {
            vdw.setNonbondedMethod(AmoebaVdwForce::CutoffPeriodic);
            vdw.setCutoffDistance(0.9);
            if (reduce) return;
            for (int i = 0; i < vdw.getNumParticles(); ++i) {
                int parent, type;
                double sig, eps, red;
                bool alch;
                vdw.getParticleParameters(i, parent, sig, eps, red, alch, type);
                vdw.setParticleParameters(i, i, sig, eps, 0.0, alch, type);
            }
        };
        const auto lj = [](AmoebaVdwForce &vdw) {
            vdw.setPotentialFunction(AmoebaVdwForce::LennardJones);
        };
        failed += vdw_only("run01 vdW taper",
                           [&](AmoebaVdwForce &v) { taper(v, false); });
        vdw_only("[info] vdW taper+reduce",
                 [&](AmoebaVdwForce &v) { taper(v, true); });
        failed += vdw_only("run01 vdW LJ", lj);
        failed += vdw_only("run01 vdW LJ taper", [&](AmoebaVdwForce &v) {
            lj(v);
            taper(v, false);
        });
        vdw_only("[info] vdW LJ taper+reduce", [&](AmoebaVdwForce &v) {
            lj(v);
            taper(v, true);
        });
    }
    std::printf("%s\n", failed ? "SOME FAILED" : "ALL PASSED");
    return failed;
}
