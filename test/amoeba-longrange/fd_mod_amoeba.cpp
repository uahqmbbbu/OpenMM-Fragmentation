// ModAmoeba 的有限差分量化：能量与力的共轭程度。
//
// ModAmoeba 返回 -E_sol + E_LR(mu_sol)。本程序用中心差分
//   g_FD = (E(x + h d) - E(x - h d)) / 2h
// 与 -F·d 比较，差值是 E_LR 能量与力不共轭的总残差沿 d 的投影，混合了三部分：
//   - E_LR 能量中 perm–ind 的系数为 1/2（-1/2 mu·E_perm 的成对分解），
//     力按极化泛函的显式导数取系数 1；
//   - 力含诱导–诱导（mutual）项，能量不含；
//   - 力按固定 mu_sol 计算，缺少 d(mu_sol)/dx 的贡献。
// 前两项在固定 mu 时也不为零，因此残差不能全部归因于偶极响应；要单独量化
// d(mu_sol)/dx，需让能量与力在固定 mu 下共轭，或增加冻结偶极的对照。
//
// 体系：test/run01/inucleic.xml 同时作为 full System 与溶质 Context 的
// System（ModAmoeba 的参数也取自后者），坐标取 istate.xml 的前 252 个原子；
// 片段间原子对由 NucleicFragment（regions = {{0, 251}}）生成。
// 全部在 Reference 上计算，mutualInducedTargetEpsilon 收紧到 1e-10。
//
// 方向：
//   - 随机单位方向（只动溶质；本体系 full 即溶质），h 单位 nm，
//     g_FD 与 -F·d 单位 kJ/mol/nm
//   - 300 K 热速度方向 d = v（nm/ps），h 单位 ps，此时 -F·v 是力的功率、
//     g_FD 是 dE/dt，两者之差即非保守功率（kJ/mol/ps）
// 对照组：极化率全部置零（mu = 0），能量与力应严格共轭，用来标定差分本身的
// 噪声。
//
// 编译运行见同目录 run_fd.sh。
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <utility>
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
#include "fragment/nucleic.h"

extern "C" void registerReferenceModifyKernelFactories();

using namespace OpenMM;

namespace {

constexpr int mod_group = 1;
constexpr double target_epsilon = 1e-10;
constexpr double temperature = 300.0;
constexpr double boltzmann = 0.00831446261815324; // kJ/mol/K

auto Multipole(System &s) -> AmoebaMultipoleForce & {
    for (int i = 0; i < s.getNumForces(); ++i)
        if (auto *f = dynamic_cast<AmoebaMultipoleForce *>(&s.getForce(i)))
            return *f;
    throw OpenMMException("no AmoebaMultipoleForce");
}

auto LoadSystem(const std::string &xml, bool zero_polarity)
    -> std::unique_ptr<System> {
    std::istringstream in(xml);
    std::unique_ptr<System> s(XmlSerializer::deserialize<System>(in));
    auto &mp = Multipole(*s);
    mp.setMutualInducedTargetEpsilon(target_epsilon);
    mp.setMutualInducedMaxIterations(1000);
    if (zero_polarity) {
        for (int i = 0; i < mp.getNumMultipoles(); ++i) {
            double q, thole, damp, pol;
            std::vector<double> d, qq;
            int ax, az, axx, ay;
            mp.getMultipoleParameters(i, q, d, qq, ax, az, axx, ay, thole, damp,
                                      pol);
            mp.setMultipoleParameters(i, q, d, qq, ax, az, axx, ay, thole, damp,
                                      0.0);
        }
    }
    return s;
}

// full Context（原生 AMOEBA + ModAmoeba）与 ModAmoeba 使用的溶质 Context
struct Setup {
    std::unique_ptr<System> full;
    std::unique_ptr<System> solute_context_system;
    VerletIntegrator full_integrator{0.001};
    VerletIntegrator solute_integrator{0.001};
    std::shared_ptr<Context> solute_context;
    std::unique_ptr<Context> context;
    int num_pairs{0};
};

auto MakeSetup(const std::string &xml, bool zero_polarity)
    -> std::unique_ptr<Setup> {
    auto setup = std::make_unique<Setup>();
    setup->full = LoadSystem(xml, zero_polarity);
    setup->solute_context_system = LoadSystem(xml, zero_polarity);
    auto &platform = Platform::getPlatformByName("Reference");
    setup->solute_context = std::make_shared<Context>(
        *setup->solute_context_system, setup->solute_integrator, platform);

    auto solute = LoadSystem(xml, zero_polarity);
    const int n = solute->getNumParticles();
    NucleicFragment fragment(*solute, {{0, n - 1}});
    fragment.Initialize();
    setup->num_pairs = static_cast<int>(fragment.nb_i.size());

    std::vector<int> map(n);
    for (int i = 0; i < n; ++i) map[i] = i;
    auto *mod = new Modify::ModAmoeba();
    mod->setSoluteToFull(map);
    mod->setNonbondedI(fragment.nb_i);
    mod->setNonbondedJ(fragment.nb_j);
    mod->setSoluteContext(setup->solute_context);
    mod->setForceGroup(mod_group);
    setup->full->addForce(mod);

    setup->context = std::make_unique<Context>(
        *setup->full, setup->full_integrator, platform);
    return setup;
}

auto Energy(Context &context, const std::vector<Vec3> &x, int groups = -1)
    -> double {
    context.setPositions(x);
    return context.getState(State::Energy, false, groups).getPotentialEnergy();
}

struct Breakdown {
    double total{0.0};  // E_full - E_sol + E_LR
    double full{0.0};   // 原生 AMOEBA
    double mod{0.0};    // -E_sol + E_LR
    double solute{0.0}; // E_sol
    [[nodiscard]] auto lr() const -> double { return mod + solute; }
};

auto Decompose(Setup &setup, const std::vector<Vec3> &x) -> Breakdown {
    Breakdown b;
    b.total = Energy(*setup.context, x);
    b.full = Energy(*setup.context, x, ~(1 << mod_group));
    b.mod = Energy(*setup.context, x, 1 << mod_group);
    // ModAmoeba 已把 x 设置到溶质 Context
    b.solute =
        setup.solute_context->getState(State::Energy).getPotentialEnergy();
    return b;
}

auto Dot(const std::vector<Vec3> &a, const std::vector<Vec3> &b) -> double {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += a[i].dot(b[i]);
    return sum;
}

auto Displace(const std::vector<Vec3> &x, const std::vector<Vec3> &d, double h)
    -> std::vector<Vec3> {
    std::vector<Vec3> result = x;
    for (std::size_t i = 0; i < x.size(); ++i) result[i] += d[i] * h;
    return result;
}

struct Direction {
    std::string name;
    std::string unit; // g_FD 与 -F·d 的单位
    std::vector<Vec3> d;
};

auto RandomUnit(int n, std::mt19937_64 &rng) -> std::vector<Vec3> {
    std::normal_distribution<double> normal;
    std::vector<Vec3> d(n);
    for (auto &v : d) v = Vec3(normal(rng), normal(rng), normal(rng));
    const double norm = std::sqrt(Dot(d, d));
    for (auto &v : d) v *= 1.0 / norm;
    return d;
}

auto ThermalVelocity(const System &system, std::mt19937_64 &rng)
    -> std::vector<Vec3> {
    std::normal_distribution<double> normal;
    std::vector<Vec3> v(system.getNumParticles());
    for (int i = 0; i < system.getNumParticles(); ++i) {
        const double sigma =
            std::sqrt(boltzmann * temperature / system.getParticleMass(i));
        v[i] = Vec3(normal(rng), normal(rng), normal(rng)) * sigma;
    }
    return v;
}

auto Report(const char *label, Setup &setup, const std::vector<Vec3> &x,
            const std::vector<Direction> &directions) -> void {
    setup.context->setPositions(x);
    const auto state = setup.context->getState(State::Energy | State::Forces);
    const auto &forces = state.getForces();
    std::printf("\n[%s] pairs=%d  E_total=% .10e kJ/mol  |F|=%.4e kJ/mol/nm\n",
                label, setup.num_pairs, state.getPotentialEnergy(),
                std::sqrt(Dot(forces, forces)));
    std::printf("  %-14s %10s %-9s %18s %18s %12s\n", "direction", "|d|", "h",
                "g_FD", "-F.d", "g_FD-(-F.d)");
    for (const auto &dir : directions) {
        const double norm = std::sqrt(Dot(dir.d, dir.d));
        const double analytic = -Dot(forces, dir.d);
        for (const double h : {1e-4, 5e-5}) {
            const double plus = Energy(*setup.context, Displace(x, dir.d, h));
            const double minus = Energy(*setup.context, Displace(x, dir.d, -h));
            const double fd = (plus - minus) / (2.0 * h);
            std::printf("  %-14s %10.4e %-9.1e % 18.10e % 18.10e % 12.4e  %s\n",
                        dir.name.c_str(), norm, h, fd, analytic, fd - analytic,
                        dir.unit.c_str());
        }
    }
}

} // namespace

auto main(int argc, char **argv) -> int {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s RUN01_DIR\n", argv[0]);
        return 2;
    }
    Platform::loadPluginsFromDirectory(Platform::getDefaultPluginsDirectory());
    registerReferenceModifyKernelFactories();

    const std::string run01 = argv[1];
    std::ifstream sys_in(run01 + "/inucleic.xml");
    const std::string xml((std::istreambuf_iterator<char>(sys_in)),
                          std::istreambuf_iterator<char>());
    std::ifstream st_in(run01 + "/istate.xml");
    std::unique_ptr<State> st(XmlSerializer::deserialize<State>(st_in));

    auto polarized = MakeSetup(xml, false);
    auto control = MakeSetup(xml, true);
    const int n = polarized->full->getNumParticles();
    const auto &all = st->getPositions();
    const std::vector<Vec3> x(all.begin(), all.begin() + n);

    std::mt19937_64 rng(20261118);
    std::vector<Direction> directions;
    for (int k = 0; k < 2; ++k) {
        directions.push_back({"random-unit-" + std::to_string(k + 1),
                              "kJ/mol/nm", RandomUnit(n, rng)});
    }
    for (int k = 0; k < 2; ++k) {
        directions.push_back({"velocity-" + std::to_string(k + 1),
                              "kJ/mol/ps (h in ps)",
                              ThermalVelocity(*polarized->full, rng)});
    }

    std::printf("System: %s/inucleic.xml, %d atoms, Reference, "
                "mutualInducedTargetEpsilon = %.0e\n",
                run01.c_str(), n, target_epsilon);
    const auto e = Decompose(*polarized, x);
    const auto e0 = Decompose(*control, x);
    std::printf("polarized: E_total=% .10e  E_full=% .10e  E_sol=% .10e  "
                "E_mod=-E_sol+E_LR=% .10e  E_LR=% .10e\n",
                e.total, e.full, e.solute, e.mod, e.lr());
    std::printf("mu = 0   : E_total=% .10e  E_full=% .10e  E_sol=% .10e  "
                "E_mod=-E_sol+E_LR=% .10e  E_LR=% .10e\n",
                e0.total, e0.full, e0.solute, e0.mod, e0.lr());
    // multipole 与 vdW 参数除极化率外相同，E_LR 之差即 mu_sol 的贡献
    std::printf("E_LR polarization part (E_LR - E_LR[mu=0]) = % .10e kJ/mol "
                "(%.3f%% of |E_LR|)\n",
                e.lr() - e0.lr(),
                100.0 * std::fabs(e.lr() - e0.lr()) / std::fabs(e.lr()));

    Report("polarized (mu_sol)", *polarized, x, directions);
    Report("control (mu = 0)", *control, x, directions);
    return 0;
}
