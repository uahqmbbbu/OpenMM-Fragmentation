// ModAmoeba 与 OpenMM 原生 AMOEBA 的对照测试（Full = Solute）。
//
// ModAmoeba 返回 -E_sol + E_LR：E_sol 来自溶质 Context，E_LR 是指定原子对 S
// 上的 multipole + vdW + 诱导。诱导偶极的求法跟随溶质 Context：Mutual 时
// nu = alpha (G + T nu) / kc 迭代到自洽，Direct 时 nu = alpha G / kc；
// 永久场 G 只含 S 上的原子对，偶极耦合 T 含溶质的全部原子对（含片段内）。
// 做法：清空 multipole covalent map，NoCutoff，mutual 极化（SCF 收紧到
// 1e-12 Debye），pair 列表取全部 i<j，此时 nu 就是原生 mutual 极化的诱导偶极：
//   - ModAmoeba（force group 1）的能量与力应为 0（-E_sol + E_LR 严格对消）
//   - E_LR = ModAmoeba + E_sol 应等于 OpenMM 原生 AMOEBA（group 0）
// 原生 mutual 极化的力是能量的精确梯度，后者因此同时检验了 E_LR 的共轭，以及
// SCF 所用的诱导场与诱导–诱导力项一致。
// S 不含全部原子对时，把 S 的补集（片段内原子对）放进 Covalent12 与
// PolarizationCovalent11（m/p/d scale 为 0，u scale 恒为 1，见 MaskComplement），
// 原生 AMOEBA 的能量就是 E_pp,S - G_S·A_full^-1·G_S / 2，与 E_LR 的定义一致，
// 同样可以要求严格对消并与原生 AMOEBA 对照；若 SCF 漏掉片段内的偶极耦合，
// 或 S 上的诱导–诱导力算了两次，这两项检查都会失败。
//
// 用例：
//   1. 两粒子 NoAxisType：检查 multipole pair 公式本身
//   2. 6 粒子覆盖全部坐标轴类型（含 vdW 缩减位点），及其镜像构型（ZThenX 手性）
//   3. 跨越盒边界的周期 full System（溶质 Context 为 NoCutoff）
//   4. full 与溶质均为 direct 极化（路线 2′）；S 含 1-5 与极化组 1-2/1-3/1-4
//      原子对（1-5 的永久–永久静电按 0.8 缩放）；SCF 不收敛、极化泛函非正定与
//      出现 NaN 时求值报错；初始化校验（映射、PME、
//      Extrapolated 极化、周期 vdW 与其他周期 Force，S 中出现 1-4 或同一极化组
//      的原子对）
//      另有 6 粒子分成三个片段、S 只含片段间原子对的 masked 用例
//   5. run01 的 252 个溶质原子：multipole only / vdW only，vdW 另覆盖
//      LennardJones 势函数（ModAmoeba 从 AmoebaVdwForce 读出）；另有真实
//      片段间原子对 S（NucleicFragment）的多极 + mutual 极化 + vdW：未屏蔽时
//      只对照 CUDA 与 Reference，masked 时严格对消并与原生 AMOEBA 对照
//   6. 蛋白测试肽（AMOEBA）：真实片段间原子对 S 含 X-PRO 的 1-5 原子对，保留
//      溶质共价关系表后 masked 对照
// 每个用例先在 Reference 上检查，再在 CUDA（double，mixed 仅作参考）上与
// Reference 平台的 E_LR 对照：OpenMM 原生 CUDA AMOEBA 与原生 Reference 自身
// 就相差 ~1e-7（相对），不适合作 CUDA 的基准，其差异只作为 dE_native 输出。
// 溶质 Context 默认放在 Reference 上，CUDA 用例因此只检验 ModAmoeba 自身；
// 另有一行溶质 Context 也在 CUDA 上的用例仅作参考。CUDA 用例按相对误差判定。
// 每个平台另检查全部 force group 一次求值、以及新坐标下单独求 ModAmoeba
// 所在 force group 的结果一致。
//
// 注意：
//   - AmoebaVdwForce::setParticleExclusions 是追加而非覆盖，无法清空 vdW 排除，
//     因此 vdW 用例将多极矩置零，并让 pair 列表跳过 OpenMM 的 vdW 排除。
//   - ZOnly 且无 x 轴原子时 OpenMM Reference 自身越界读取，该用例仅作参考。
//
// 编译运行见同目录 run.sh。
#include <algorithm>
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
#include <openmm/HarmonicBondForce.h>
#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/State.h>
#include <openmm/System.h>
#include <openmm/VerletIntegrator.h>
#include <openmm/serialization/XmlSerializer.h>

#include "ModAmoeba.h"
#include "fragment/nucleic.h"
#include "fragment/protein.h"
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
    // 溶质 Context 所在平台
    std::string solute_name{"Reference"};
    std::map<std::string, std::string> solute_properties;
};

auto Label(const PlatformCase &platform) -> std::string {
    const auto precision = [](const auto &properties) {
        const auto it = properties.find("Precision");
        return it == properties.end() ? std::string() : "/" + it->second;
    };
    std::string label = platform.name + precision(platform.properties);
    if (platform.solute_name != "Reference") {
        label +=
            "+" + platform.solute_name + precision(platform.solute_properties);
    }
    return label;
}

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

// 只保留 AMOEBA multipole/vdW，NoCutoff，清空所有排除（keep_covalent 时保留
// 多极的共价关系表）
void Sanitize(System &s, bool zero_vdw, bool keep_covalent = false) {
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
    mp.setMutualInducedTargetEpsilon(1e-12);
    mp.setMutualInducedMaxIterations(500);
    for (int i = 0; i < mp.getNumMultipoles() && !keep_covalent; ++i)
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

auto MaxNorm(const std::vector<Vec3> &forces) -> double {
    double result = 0.0;
    for (const auto &f : forces) result = std::max(result, f.dot(f));
    return std::sqrt(result);
}

auto MaxDiff(const std::vector<Vec3> &a, const std::vector<Vec3> &b) -> double {
    double result = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        result = std::max(result, (a[i] - b[i]).dot(a[i] - b[i]));
    return std::sqrt(result);
}

// 测试用的 System 与溶质 Context 一并创建；溶质 Context 须比 full Context
// 活得久，由 shared_ptr 交给 ModAmoeba 持有。after_create 在 Context 创建后
// 修改其 System：原生 Kernel 已保存创建时的参数，ModAmoeba 初始化时才读取
// System，借此只让 ModAmoeba 看到修改后的参数
auto MakeSoluteContext(const std::string &xml, const PlatformCase &platform,
                       const std::function<void(System &)> &after_create = {})
    -> std::shared_ptr<Context> {
    struct Holder {
        std::unique_ptr<System> system;
        VerletIntegrator integrator{0.001};
        std::unique_ptr<Context> context;
    };
    auto holder = std::make_shared<Holder>();
    holder->system = FromXml(xml);
    // XML 不保存 useDispersionCorrection，反序列化后恢复为默认的 true；
    // 色散校正是与坐标无关的整体项，不属于原子对，对照时关闭
    for (int i = 0; i < holder->system->getNumForces(); ++i)
        if (auto *v =
                dynamic_cast<AmoebaVdwForce *>(&holder->system->getForce(i)))
            v->setUseDispersionCorrection(false);
    holder->context = std::make_unique<Context>(
        *holder->system, holder->integrator,
        Platform::getPlatformByName(platform.solute_name),
        platform.solute_properties);
    if (after_create) after_create(*holder->system);
    return {holder, holder->context.get()};
}

// 返回 0 表示通过
using PairFilter = std::function<bool(int, int)>;

// baseline 为空时（Reference）检查 ModAmoeba 为零、E_LR 与同平台的 OpenMM
// 原生 AMOEBA 一致，并记录 E_LR 作为 baseline；否则与 baseline 对照 E_LR。
// solute_xml 为溶质 Context 的 System（ModAmoeba 的唯一参数来源），空串表示
// 与 xml 相同。cancel_check 为 false 时（S 不含全部原子对，-E_sol + E_LR
// 不为零）不检查对消，Reference 只产生 baseline
auto CompareImpl(const char *name, const std::string &xml,
                 const std::string &solute_xml, const std::vector<Vec3> &pos,
                 double tol, const PairFilter &keep,
                 const PlatformCase &platform, Result &baseline,
                 bool native_check, bool cancel_check) -> int {
    auto full = FromXml(xml);
    const int n = full->getNumParticles();
    Vdw(*full).setUseDispersionCorrection(false);
    auto solute_context =
        MakeSoluteContext(solute_xml.empty() ? xml : solute_xml, platform);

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
    mod->setSoluteContext(solute_context);
    mod->setForceGroup(1);
    full->addForce(mod);

    VerletIntegrator integ(0.001);
    Context ctx(*full, integ, Platform::getPlatformByName(platform.name),
                platform.properties);
    ctx.setPositions(pos);

    const auto native = Evaluate(ctx, 1 << 0);
    const auto modified = Evaluate(ctx, 1 << 1);
    // ModAmoeba 求值时已把当前坐标设置到溶质 Context
    const auto sol = Evaluate(*solute_context, -1);
    Result lr{.energy = modified.energy + sol.energy, .forces = sol.forces};
    for (int i = 0; i < n; ++i) lr.forces[i] += modified.forces[i];

    const bool against_native = baseline.forces.empty();
    const auto &ref = against_native ? native : baseline;
    const double native_err = std::fabs(native.energy - lr.energy);
    if (against_native) baseline = lr;
    const double ferr = MaxDiff(lr.forces, ref.forces);
    const double fmax = MaxNorm(ref.forces);
    const double eerr = std::fabs(lr.energy - ref.energy);
    if (n <= 10 && platform.rel_tol == 0.0) {
        for (int i = 0; i < n; ++i) {
            const auto d = lr.forces[i] - ref.forces[i];
            std::printf("    atom %d |dF_lr| = %.3e  |F_mod| = %.3e\n", i,
                        std::sqrt(d.dot(d)),
                        std::sqrt(modified.forces[i].dot(modified.forces[i])));
        }
    }

    // -E_sol + E_LR 严格对消
    const double zero_e = std::fabs(modified.energy);
    const double zero_f = MaxNorm(modified.forces);
    bool ok;
    if (platform.rel_tol == 0.0) {
        ok = !cancel_check || (zero_e < tol && zero_f < tol);
        // 原生 AMOEBA 为 PME 时与 E_LR 不可比，只检查对消并产生 baseline
        if (native_check) ok = ok && eerr < tol && ferr < tol;
    } else {
        const double erel = eerr / std::max(1.0, std::fabs(ref.energy));
        const double frel = ferr / std::max(1.0, fmax);
        const double zrel_e = zero_e / std::max(1.0, std::fabs(sol.energy));
        const double zrel_f = zero_f / std::max(1.0, MaxNorm(sol.forces));
        ok = erel < platform.rel_tol && frel < platform.rel_tol;
        if (cancel_check) {
            ok = ok && zrel_e < platform.rel_tol && zrel_f < platform.rel_tol;
        }
    }

    // 全部 force group 一次求值应等于分组求值之和；新坐标下单独求 ModAmoeba
    // 的 group 也须给出同样结果（不再依赖同一次求值中的其他 Force）
    {
        const double rel_tol =
            platform.rel_tol == 0.0 ? 1e-10 : platform.rel_tol;
        std::vector<Vec3> shifted = pos;
        for (auto &p : shifted) p += Vec3(1e-4, -2e-4, 3e-4);
        ctx.setPositions(shifted);
        const double e_all = Evaluate(ctx, (1 << 0) | (1 << 1)).energy;
        const double e_native = Evaluate(ctx, 1 << 0).energy;
        const double e_sum = e_native + Evaluate(ctx, 1 << 1).energy;
        const double scale = std::max(1.0, std::fabs(e_native));
        if (std::fabs(e_all - e_sum) / scale >= rel_tol) {
            std::printf("    all-groups energy mismatch: %.12e vs %.12e\n",
                        e_all, e_sum);
            ok = false;
        }
        for (auto &p : shifted) p += Vec3(-2e-4, 1e-4, 1e-4);
        ctx.setPositions(shifted);
        const double e_mod = Evaluate(ctx, 1 << 1).energy;
        const double e_rest = Evaluate(ctx, (1 << 0) | (1 << 1)).energy -
                              Evaluate(ctx, 1 << 0).energy;
        if (std::fabs(e_mod - e_rest) / scale >= rel_tol) {
            std::printf("    group-1-only energy mismatch: %.12e vs %.12e\n",
                        e_mod, e_rest);
            ok = false;
        }
    }

    std::printf("%-22s %-20s n=%4d  E_ref=% .12e  E_lr=% .12e  |dE|=%.3e  "
                "max|dF|=%.3e (max|F|=%.3e)  |E_mod|=%.3e max|F_mod|=%.3e",
                name, Label(platform).c_str(), n, ref.energy, lr.energy, eerr,
                ferr, fmax, zero_e, zero_f);
    if (!against_native) std::printf("  |dE_native|=%.3e", native_err);
    std::printf("  %s\n",
                ok ? "PASS" : (platform.informational ? "INFO" : "FAIL"));
    return ok || platform.informational ? 0 : 1;
}

std::vector<PlatformCase> platforms;

auto Compare(const char *name, const std::string &xml,
             const std::vector<Vec3> &pos, double tol,
             const PairFilter &keep = {}, bool native_check = true,
             const std::string &solute_xml = {}, bool cancel_check = true)
    -> int {
    int failed = 0;
    Result baseline;
    for (const auto &platform : platforms) {
        try {
            failed += CompareImpl(name, xml, solute_xml, pos, tol, keep,
                                  platform, baseline, native_check,
                                  cancel_check);
        } catch (const std::exception &e) {
            std::printf("%-22s %-20s EXCEPTION: %s\n", name,
                        Label(platform).c_str(), e.what());
            failed += platform.informational ? 0 : 1;
        }
    }
    return failed;
}

// 初始化应报错且信息含 expected；configure 修改 ModAmoeba 或溶质 Context
auto ExpectRejected(
    const char *name, const std::string &xml, const char *expected,
    const std::function<void(Modify::ModAmoeba &mod,
                             const PlatformCase &platform)> &configure) -> int {
    int failed = 0;
    for (const auto &platform : platforms) {
        bool rejected = false;
        std::string message = "no exception";
        try {
            auto full = FromXml(xml);
            auto *mod = new Modify::ModAmoeba();
            const int n = full->getNumParticles();
            std::vector<int> map(n);
            for (int i = 0; i < n; ++i) map[i] = i;
            mod->setSoluteToFull(map);
            mod->setNonbondedI({0});
            mod->setNonbondedJ({1});
            configure(*mod, platform);
            full->addForce(mod);
            VerletIntegrator integ(0.001);
            Context ctx(*full, integ,
                        Platform::getPlatformByName(platform.name),
                        platform.properties);
        } catch (const OpenMMException &e) {
            message = e.what();
            rejected = message.find(expected) != std::string::npos;
        }
        std::printf(
            "%-22s %-20s %s%s\n", name, Label(platform).c_str(),
            rejected ? "PASS" : "FAIL: ", rejected ? "" : message.c_str());
        failed += rejected ? 0 : 1;
    }
    return failed;
}

// ModAmoeba 初始化应成功，求值时报错且信息含 expected；after_create 见
// MakeSoluteContext。连续两次求值都须报错：失败后清零的 nu 不得让第二次
// 求值误判为收敛。reference_only 时只在 Reference 上检查
auto ExpectEvaluationRejected(
    const char *name, const std::string &xml, const std::vector<Vec3> &pos,
    const char *expected, const std::function<void(System &)> &after_create,
    bool reference_only = false) -> int {
    int failed = 0;
    for (const auto &platform : platforms) {
        if (reference_only && platform.name != "Reference") continue;
        int rejected = 0;
        std::string message = "no exception";
        try {
            auto full = FromXml(xml);
            Vdw(*full).setUseDispersionCorrection(false);
            const int n = full->getNumParticles();
            std::vector<int> map(n), nb_i, nb_j;
            for (int i = 0; i < n; ++i) {
                map[i] = i;
                for (int j = i + 1; j < n; ++j) {
                    nb_i.push_back(i);
                    nb_j.push_back(j);
                }
            }
            auto *mod = new Modify::ModAmoeba();
            mod->setSoluteToFull(map);
            mod->setNonbondedI(nb_i);
            mod->setNonbondedJ(nb_j);
            mod->setSoluteContext(MakeSoluteContext(xml, platform, after_create));
            mod->setForceGroup(1);
            full->addForce(mod);
            VerletIntegrator integ(0.001);
            Context ctx(*full, integ,
                        Platform::getPlatformByName(platform.name),
                        platform.properties);
            ctx.setPositions(pos);
            for (int k = 0; k < 2; ++k) {
                try {
                    Evaluate(ctx, 1 << 1);
                    message = "no exception";
                } catch (const OpenMMException &e) {
                    message = e.what();
                    if (message.find(expected) != std::string::npos) {
                        ++rejected;
                    }
                }
            }
        } catch (const OpenMMException &e) {
            message = std::string("during setup: ") + e.what();
        }
        const bool ok = rejected == 2;
        std::printf("%-22s %-20s %s%s\n", name, Label(platform).c_str(),
                    ok ? "PASS" : "FAIL: ", ok ? "" : message.c_str());
        failed += ok ? 0 : 1;
    }
    return failed;
}

// S 的补集（keep 为 false 的原子对，即片段内原子对）放进 Covalent12 与
// PolarizationCovalent11：OpenMM 原生 AMOEBA 对这些原子对取 mScale = pScale =
// dScale = 0（无永久–永久作用、不贡献永久场），uScale 恒为 1（mutual 极化的
// 偶极耦合照常计入）。于是原生能量 = E_pp,S - G_S·A_full^-1·G_S / 2 + S 上的
// vdW（mask_vdw 时把补集加入 vdW 排除；setParticleExclusions 是追加，只传入
// 尚未排除的原子）。原有的共价关系只保留 S 中的原子对（Sanitize 清空关系表
// 时没有原有关系），补集的原子对只按 Covalent12 与 PolarizationCovalent11
// 缩放。须在 Sanitize 之后调用
void MaskComplement(System &s, const std::function<bool(int, int)> &keep,
                    bool mask_vdw) {
    const int n = s.getNumParticles();
    std::vector<std::vector<int>> intra(n);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (!keep(i, j)) {
                intra[i].push_back(j);
                intra[j].push_back(i);
            }
    auto &mp = Multipole(s);
    for (int i = 0; i < n; ++i) {
        for (int t = 0; t < AmoebaMultipoleForce::CovalentEnd; ++t) {
            const auto type = AmoebaMultipoleForce::CovalentType(t);
            std::vector<int> atoms, kept;
            mp.getCovalentMap(i, type, atoms);
            for (const int j : atoms)
                if (keep(i, j)) kept.push_back(j);
            if (type == AmoebaMultipoleForce::Covalent12 ||
                type == AmoebaMultipoleForce::PolarizationCovalent11)
                kept.insert(kept.end(), intra[i].begin(), intra[i].end());
            mp.setCovalentMap(i, type, kept);
        }
    }
    if (!mask_vdw) return;
    auto &vdw = Vdw(s);
    for (int i = 0; i < n; ++i) {
        std::vector<int> existing;
        vdw.getParticleExclusions(i, existing);
        const std::set<int> excluded(existing.begin(), existing.end());
        std::vector<int> added;
        for (const int j : intra[i])
            if (!excluded.count(j)) added.push_back(j);
        vdw.setParticleExclusions(i, added);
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
        // 溶质 Context 也在 CUDA 上：检验同一线程上切换 CUDA Context，
        // 原生 CUDA AMOEBA 与 Reference 的差异使其只作参考
        platforms.push_back({.name = "CUDA",
                             .properties = {{"Precision", "double"}},
                             .rel_tol = 1e-6,
                             .informational = true,
                             .solute_name = "CUDA",
                             .solute_properties = {{"Precision", "double"}}});
    } else {
        std::printf("CUDA platform unavailable: Reference only\n");
    }
    const std::string run01 = argc > 1 ? argv[1] : "";
    const std::string protein_dir = argc > 2 ? argv[2] : "";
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

        // 周期 full System：粒子间无键，CUDA 重排时会把每个粒子单独平移回盒内，
        // ModAmoeba 取溶质坐标与计算 E_LR 时都须扣除 posCellOffsets。
        // 溶质 Context 按改动后的 prepare_system.py 使用 NoCutoff、非周期；
        // full 的原生 AMOEBA 为 PME，与 E_LR 不可比，只检查对消并以
        // Reference 的 E_LR 作 baseline
        std::unique_ptr<System> p(BuildSmall({
            {M::ZThenX, 1, 2, 3},
            {M::Bisector, 0, 2, -1},
            {M::ZBisect, 0, 3, 4},
            {M::ThreeFold, 0, 1, 4},
            {M::ZOnly, 2, 0, -1},
            {M::NoAxisType, -1, -1, -1},
        }));
        Sanitize(*p, false);
        const std::string solute_xml = Xml(*p);
        p->setDefaultPeriodicBoxVectors({2, 0, 0}, {0, 2, 0}, {0, 0, 2});
        Multipole(*p).setNonbondedMethod(AmoebaMultipoleForce::PME);
        Multipole(*p).setCutoffDistance(0.7);
        std::vector<Vec3> straddle = pos;
        for (auto &q : straddle) q += Vec3(1.95, -0.05, 1.98);
        failed += Compare("frames (periodic)", Xml(*p), straddle, 1e-8, {},
                          false, solute_xml);

        // full 与溶质均为 direct 极化：nu = alpha G / kc，同样严格对消
        std::unique_ptr<System> direct(BuildSmall({
            {M::ZThenX, 1, 2, 3},
            {M::Bisector, 0, 2, -1},
            {M::ZBisect, 0, 3, 4},
            {M::ThreeFold, 0, 1, 4},
            {M::ZOnly, 2, 0, -1},
            {M::NoAxisType, -1, -1, -1},
        }));
        Sanitize(*direct, false);
        Multipole(*direct).setPolarizationType(AmoebaMultipoleForce::Direct);
        failed += Compare("frames (direct)", Xml(*direct), pos, 1e-8);

        // 三个片段 {0, 1}、{2, 3}、{4, 5}，S 只含片段间原子对。片段内原子对
        // 用 MaskComplement 屏蔽后原生 AMOEBA 即 E_LR 的精确基准：G 不含片段内
        // 永久场，偶极耦合含全部原子对。mutual 与 direct 各一次（direct 时
        // 偶极之间不耦合，屏蔽与否只改变永久场）
        {
            const auto inter = [](int i, int j) { return i / 2 != j / 2; };
            std::unique_ptr<System> masked(BuildSmall({
                {M::ZThenX, 1, 2, 3},
                {M::Bisector, 0, 2, -1},
                {M::ZBisect, 0, 3, 4},
                {M::ThreeFold, 0, 1, 4},
                {M::ZOnly, 2, 0, -1},
                {M::NoAxisType, -1, -1, -1},
            }));
            Sanitize(*masked, false);
            MaskComplement(*masked, inter, true);
            failed += Compare("frames (3 fragments)", Xml(*masked), pos, 1e-8,
                              inter);
            Multipole(*masked).setPolarizationType(
                AmoebaMultipoleForce::Direct);
            failed += Compare("frames (3 frag direct)", Xml(*masked), pos,
                              1e-8, inter);
        }

        // S 含溶质共价关系表中的 1-5 原子对（相邻片段连接处，如 X-PRO）与
        // 极化组 1-2/1-3/1-4 原子对：前者永久–永久静电按 0.8 缩放，后者各
        // scale 均为 1。S 取全部原子对，溶质与原生 AMOEBA 使用同一张关系表，
        // 应严格对消并与原生一致
        {
            std::unique_ptr<System> covalent(BuildSmall({
                {M::ZThenX, 1, 2, 3},
                {M::Bisector, 0, 2, -1},
                {M::ZBisect, 0, 3, 4},
                {M::ThreeFold, 0, 1, 4},
                {M::ZOnly, 2, 0, -1},
                {M::NoAxisType, -1, -1, -1},
            }));
            Sanitize(*covalent, false);
            auto &mp = Multipole(*covalent);
            const auto relate = [&mp](M::CovalentType type,
                                      const std::vector<std::pair<int, int>>
                                          &pairs) {
                std::vector<std::vector<int>> lists(6);
                for (const auto &[i, j] : pairs) {
                    lists[i].push_back(j);
                    lists[j].push_back(i);
                }
                for (int i = 0; i < 6; ++i) mp.setCovalentMap(i, type, lists[i]);
            };
            relate(M::Covalent15, {{0, 4}, {1, 5}, {2, 5}});
            relate(M::PolarizationCovalent12, {{0, 3}});
            relate(M::PolarizationCovalent13, {{1, 4}});
            relate(M::PolarizationCovalent14, {{3, 5}});
            failed += Compare("frames (1-5 in S)", Xml(*covalent), pos, 1e-8);
        }

        // SCF 不收敛：原生 Kernel 保留 500 次的上限，ModAmoeba 只读到 1 次
        failed += ExpectEvaluationRejected(
            "scf not converged", Xml(*s), pos,
            "inter-fragment induced dipoles did not converge",
            [](System &solute) {
                Multipole(solute).setMutualInducedMaxIterations(1);
            });
    }

    // 极化泛函非正定：两个异号点电荷，ModAmoeba 读到的极化率放大到
    //     10 nm^3（原生 Kernel 保留原值，自身 SCF 正常）。nu = 0 时初始残差
    //     即 G，沿键轴且两原子同向，正是 A 的本征向量，本征值
    //     kc / alpha - 2 kc / r^3 < 0，第一步就遇到负曲率
    {
        std::unique_ptr<System> s(
            BuildSmall({{5, -1, -1, -1}, {5, -1, -1, -1}}));
        Sanitize(*s, true);
        auto &mp = Multipole(*s);
        for (int i = 0; i < 2; ++i) {
            double q, thole, damp, pol;
            std::vector<double> d, qq;
            int ax, az, axx, ay;
            mp.getMultipoleParameters(i, q, d, qq, ax, az, axx, ay, thole,
                                      damp, pol);
            mp.setMultipoleParameters(i, i == 0 ? 0.3 : -0.3,
                                      std::vector<double>(3, 0.0),
                                      std::vector<double>(9, 0.0), ax, az, axx,
                                      ay, thole, damp, pol);
        }
        failed += ExpectEvaluationRejected(
            "scf not pos. definite", Xml(*s), {{0, 0, 0}, {0.2, 0, 0}},
            "inter-fragment polarization is not positive definite",
            [](System &solute) {
                auto &m = Multipole(solute);
                for (int i = 0; i < 2; ++i) {
                    double q, thole, damp, pol;
                    std::vector<double> d, qq;
                    int ax, az, axx, ay;
                    m.getMultipoleParameters(i, q, d, qq, ax, az, axx, ay,
                                             thole, damp, pol);
                    m.setMultipoleParameters(i, q, d, qq, ax, az, axx, ay,
                                             thole, damp, 10.0);
                }
            });

        // 坐标含 NaN：p·Ap 为 NaN，应报 non-finite 而非“非正定”。原生 Kernel
        // 保留 Direct（不做 SCF，不会先行报错），ModAmoeba 读到 Mutual。只在
        // Reference 上检查：CUDA 的定点场累加会把 NaN 变成有限的大数
        Multipole(*s).setPolarizationType(AmoebaMultipoleForce::Direct);
        failed += ExpectEvaluationRejected(
            "scf non-finite", Xml(*s), {{0, 0, 0}, {std::nan(""), 0, 0}},
            "inter-fragment polarization produced a non-finite value",
            [](System &solute) {
                Multipole(solute).setPolarizationType(
                    AmoebaMultipoleForce::Mutual);
            },
            true);
    }

    // 4. 初始化校验：full System 保持合法，只检验 ModAmoeba 自身对 solute
    //    参数与溶质 Context 的校验
    {
        using M = AmoebaMultipoleForce;
        std::unique_ptr<System> s(
            BuildSmall({{M::ZOnly, 1, -1, -1}, {M::NoAxisType, -1, -1, -1}}));
        Sanitize(*s, false);
        const std::string xml = Xml(*s);
        const auto context_of = [](const std::string &x) {
            return [x](Modify::ModAmoeba &mod, const PlatformCase &platform) {
                mod.setSoluteContext(MakeSoluteContext(x, platform));
            };
        };

        // 坐标轴原子非法的情况由溶质 Context 自身的初始化（OpenMM
        // AmoebaMultipoleForceImpl）先行拒绝，ModAmoeba 已无独立的参数来源

        // 未设置溶质 Context
        failed += ExpectRejected(
            "no solute context", xml, "solute Context",
            [](Modify::ModAmoeba &, const PlatformCase &) {});

        // 溶质 Context 与 solute-to-full 映射的粒子数不一致
        std::unique_ptr<System> three(
            BuildSmall({{M::NoAxisType, -1, -1, -1},
                        {M::NoAxisType, -1, -1, -1},
                        {M::NoAxisType, -1, -1, -1}}));
        Sanitize(*three, false);
        failed +=
            ExpectRejected("solute context size", xml, "solute mapping",
                           context_of(Xml(*three)));

        // 溶质 Context 的多极静电为 PME（旧版 prepare_system.py 生成的 XML）
        std::unique_ptr<System> pme(
            BuildSmall({{M::ZOnly, 1, -1, -1}, {M::NoAxisType, -1, -1, -1}}));
        Sanitize(*pme, false);
        pme->setDefaultPeriodicBoxVectors({2, 0, 0}, {0, 2, 0}, {0, 0, 2});
        Multipole(*pme).setNonbondedMethod(AmoebaMultipoleForce::PME);
        Multipole(*pme).setCutoffDistance(0.7);
        failed += ExpectRejected("solute context PME", xml, "NoCutoff",
                                 context_of(Xml(*pme)));

        // 溶质 Context 为 Extrapolated 极化：S 上没有对应的泛函
        std::unique_ptr<System> extrapolated(
            BuildSmall({{M::ZOnly, 1, -1, -1}, {M::NoAxisType, -1, -1, -1}}));
        Sanitize(*extrapolated, false);
        Multipole(*extrapolated)
            .setPolarizationType(AmoebaMultipoleForce::Extrapolated);
        failed += ExpectRejected("solute extrapolated", xml, "Direct or Mutual",
                                 context_of(Xml(*extrapolated)));

        // S 中的原子对在溶质中为 1-4 或同一极化组：m/p/d scale 不为 1，
        // E_LR 无法与 -E_sol 对消，初始化时拒绝
        const auto related = [&](M::CovalentType type) {
            std::unique_ptr<System> t(BuildSmall(
                {{M::ZOnly, 1, -1, -1}, {M::NoAxisType, -1, -1, -1}}));
            Sanitize(*t, false);
            Multipole(*t).setCovalentMap(0, type, {1});
            Multipole(*t).setCovalentMap(1, type, {0});
            return Xml(*t);
        };
        failed += ExpectRejected("pair is 1-4 covalent", xml,
                                 "1-2, 1-3 or 1-4 covalent pair",
                                 context_of(related(M::Covalent14)));
        failed += ExpectRejected(
            "pair in pol. group", xml, "same polarization group",
            context_of(related(M::PolarizationCovalent11)));

        // 多极为 NoCutoff 但 vdW 为 CutoffPeriodic：溶质仍是周期的
        std::unique_ptr<System> vdw_periodic(
            BuildSmall({{M::ZOnly, 1, -1, -1}, {M::NoAxisType, -1, -1, -1}}));
        Sanitize(*vdw_periodic, false);
        vdw_periodic->setDefaultPeriodicBoxVectors({2, 0, 0}, {0, 2, 0},
                                                   {0, 0, 2});
        Vdw(*vdw_periodic).setNonbondedMethod(AmoebaVdwForce::CutoffPeriodic);
        Vdw(*vdw_periodic).setCutoffDistance(0.7);
        failed += ExpectRejected("solute context vdW PBC", xml,
                                 "vdW must use NoCutoff",
                                 context_of(Xml(*vdw_periodic)));

        // 多极与 vdW 都为 NoCutoff，但另有使用周期边界的 Force
        std::unique_ptr<System> bond_periodic(
            BuildSmall({{M::ZOnly, 1, -1, -1}, {M::NoAxisType, -1, -1, -1}}));
        Sanitize(*bond_periodic, false);
        bond_periodic->setDefaultPeriodicBoxVectors({2, 0, 0}, {0, 2, 0},
                                                    {0, 0, 2});
        auto *bond = new HarmonicBondForce();
        bond->addBond(0, 1, 0.1, 1000.0);
        bond->setUsesPeriodicBoundaryConditions(true);
        bond_periodic->addForce(bond);
        failed += ExpectRejected("solute context PBC", xml, "non-periodic",
                                 context_of(Xml(*bond_periodic)));
    }

    // 5. run01 前 252 个原子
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
        // configure 设置 vdW 的势函数，ModAmoeba 应从 Force 读出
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
        // 真实片段间原子对 S（NucleicFragment，按原始 System 的键连生成）：
        // 多极 + mutual 极化 + vdW。S 不含片段内原子对，没有原生基准，也不再
        // 对消，只检查 CUDA 与 Reference 的 E_LR 一致，覆盖 S 不完整时的原子对
        // 索引与场累加
        {
            NucleicFragment fragment(*s, {{0, s->getNumParticles() - 1}});
            fragment.Initialize();
            std::set<std::pair<int, int>> fragment_pairs;
            for (std::size_t k = 0; k < fragment.nb_i.size(); ++k) {
                const int i = fragment.nb_i[k], j = fragment.nb_j[k];
                fragment_pairs.emplace(std::min(i, j), std::max(i, j));
            }
            std::printf("run01 fragment pairs: %zu of %d\n",
                        fragment_pairs.size(),
                        s->getNumParticles() * (s->getNumParticles() - 1) / 2);
            auto t = FromXml(original);
            Sanitize(*t, false);
            failed += Compare(
                "run01 fragments", Xml(*t), pos, 1e-8,
                [&](int i, int j) { return fragment_pairs.count({i, j}) > 0; },
                false, {}, false);

            // 同一 S 去掉原有的 vdW 排除后，补集用 MaskComplement 屏蔽：原生
            // AMOEBA 给出 E_LR 的精确基准（片段内偶极耦合照常计入）
            auto m = FromXml(original);
            Sanitize(*m, false);
            auto &vdw = Vdw(*m);
            std::set<std::pair<int, int>> vdw_excluded;
            for (int i = 0; i < vdw.getNumParticles(); ++i) {
                std::vector<int> e;
                vdw.getParticleExclusions(i, e);
                for (const int j : e)
                    vdw_excluded.emplace(std::min(i, j), std::max(i, j));
            }
            const auto keep = [&](int i, int j) {
                return fragment_pairs.count({i, j}) > 0 &&
                       vdw_excluded.count({i, j}) == 0;
            };
            MaskComplement(*m, keep, true);
            failed += Compare("run01 fragments masked", Xml(*m), pos, 1e-8,
                              keep);
        }
        failed += vdw_only("run01 vdW only", [](AmoebaVdwForce &) {});
        failed += vdw_only("run01 vdW LJ", [](AmoebaVdwForce &vdw) {
            vdw.setPotentialFunction(AmoebaVdwForce::LennardJones);
        });
    }
    // 6. 蛋白测试肽（ACE-KAVYNTWSHLIGFCPQM-NME，AMOEBA）：S 为 ProteinFragment
    //    的片段间原子对，保留溶质的共价关系表。X-PRO 处 X 的 N/HA/CB 与 PRO 的
    //    CD 为 1-5 原子对，落在 S 中，永久–永久静电须按 0.8 缩放；片段内原子对
    //    用 MaskComplement 屏蔽后原生 AMOEBA 即 E_LR 的精确基准
    if (!protein_dir.empty()) {
        std::ifstream sys_in(protein_dir + "/isolute.xml");
        std::unique_ptr<System> s(XmlSerializer::deserialize<System>(sys_in));
        std::ifstream st_in(protein_dir + "/istate.xml");
        std::unique_ptr<State> st(XmlSerializer::deserialize<State>(st_in));
        const int n = s->getNumParticles();
        const auto &all = st->getPositions();
        const std::vector<Vec3> pos(all.begin(), all.begin() + n);
        const auto info =
            ReadProteinResidueInfo(protein_dir + "/iprotein.res", n);
        ProteinFragment fragment(*s, {{0, n - 1}}, info);
        fragment.Initialize();
        std::set<std::pair<int, int>> fragment_pairs;
        for (std::size_t k = 0; k < fragment.nb_i.size(); ++k) {
            const int i = fragment.nb_i[k], j = fragment.nb_j[k];
            fragment_pairs.emplace(std::min(i, j), std::max(i, j));
        }
        const auto keep = [&](int i, int j) {
            return fragment_pairs.count({std::min(i, j), std::max(i, j)}) > 0;
        };
        auto m = FromXml(Xml(*s));
        Sanitize(*m, false, true);
        // amoeba2018 中 SER OG 的四极矩迹不为零（相对 2e-5）。OpenMM Reference
        // 在局部坐标系转成球谐分量再旋转，ModAmoeba 先在笛卡尔坐标下旋转再
        // 转换，两者只对无迹四极矩一致（OpenMM CUDA 的处理又不同），残余约
        // 1e-6 kJ/mol。这里去掉迹，使严格对照只检验原子对 S 与缩放
        {
            auto &mp = Multipole(*m);
            for (int i = 0; i < mp.getNumMultipoles(); ++i) {
                double q, thole, damp, pol;
                std::vector<double> d, qq;
                int ax, az, axx, ay;
                mp.getMultipoleParameters(i, q, d, qq, ax, az, axx, ay, thole,
                                          damp, pol);
                const double trace = (qq[0] + qq[4] + qq[8]) / 3.0;
                for (const int k : {0, 4, 8}) qq[k] -= trace;
                mp.setMultipoleParameters(i, q, d, qq, ax, az, axx, ay, thole,
                                          damp, pol);
            }
        }
        int pairs_15 = 0;
        for (const auto &[i, j] : fragment_pairs) {
            std::vector<int> atoms;
            Multipole(*m).getCovalentMap(i, AmoebaMultipoleForce::Covalent15,
                                         atoms);
            pairs_15 += std::ranges::count(atoms, j) > 0 ? 1 : 0;
        }
        std::printf("protein fragment pairs: %zu, of which 1-5: %d\n",
                    fragment_pairs.size(), pairs_15);
        if (pairs_15 == 0) {
            std::printf("protein: expected 1-5 pairs in S (X-PRO)  FAIL\n");
            ++failed;
        }
        MaskComplement(*m, keep, true);
        failed += Compare("protein frag. masked", Xml(*m), pos, 1e-8, keep);
    }
    std::printf("%s\n", failed ? "SOME FAILED" : "ALL PASSED");
    return failed;
}
