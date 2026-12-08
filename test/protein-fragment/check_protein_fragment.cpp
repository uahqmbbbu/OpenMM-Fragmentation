// 蛋白分块（ProteinFragment）的检查。
//
// 正常体系（ACE-KAVYNTWSHLIGFCPQM-NME，含 GLY、PRO、HIS）:
//   1. 片段数：n 个链中残基给出 n 个主片段与 n-1 个重叠片段
//   2. 组成：主片段 = 中心残基 + C3H7NO（ACE、NME 两侧封端），kind
//      与中心残基一致；重叠片段恰为 C3H7NO（NMA）
//   3. 几何：封端 H 放置后片段内最短原子间距不小于 0.09 nm
//   4. 成键项覆盖：每个键、键角、二面角（键图上 2/3/4 原子路径）被
//      片段按符号累加后恰好覆盖 1 次，保证溶质的成键能全部由模型给出
//   5. 序列化往返后片段不变
// 错误体系（在内存中改动残基信息或 System）:
//   N 端未封端、C 端未封端、不支持的残基名、二硫键、残基跨 region、
//   HAngles 式约束（氢有两个键连原子）、坐标未按分子展开（链在周期边界处
//   断开，片段内成键原子相距一个盒长）、残基信息中残基序号重复（多链各自编号）
//
// 编译运行见同目录 run.sh；可选第四个参数为输出 XYZ 文件。
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <openmm/HarmonicBondForce.h>
#include <openmm/State.h>
#include <openmm/System.h>
#include <openmm/serialization/XmlSerializer.h>

#include "element.h"
#include "fragment/protein.h"
#include "fragment/serialize.h"
#include "infer/input_builder.h"

namespace {

int failures = 0;

auto Check(bool ok, const std::string &what) -> void {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

template <typename T>
auto LoadXml(const std::string &path) -> std::unique_ptr<T> {
    std::ifstream file(path);
    if (!file) { throw std::runtime_error("cannot open " + path); }
    return std::unique_ptr<T>(OpenMM::XmlSerializer::deserialize<T>(file));
}

auto Formula(const std::vector<int> &atomic_numbers) -> std::map<int, int> {
    std::map<int, int> formula;
    for (const int z : atomic_numbers) { ++formula[z]; }
    return formula;
}

auto FormulaText(const std::map<int, int> &formula) -> std::string {
    std::string text;
    for (const auto &[z, n] : formula) {
        text += ElementFromAtomicNumber(z) + std::to_string(n);
    }
    return text;
}

// 期望抛出含 keyword 的异常
auto ExpectError(const std::string &what, const std::string &keyword,
                 const std::function<void()> &body) -> void {
    try {
        body();
        Check(false, what + ": no error");
    } catch (const std::exception &e) {
        const std::string message = e.what();
        const bool ok = message.find(keyword) != std::string::npos;
        Check(ok, what + ": " + message);
    }
}

auto CheckNormal(const OpenMM::System &system,
                 const std::vector<OpenMM::Vec3> &positions,
                 const ProteinResidueInfo &info, const std::string &xyz_path)
    -> void {
    const int N = system.getNumParticles();
    const std::vector<std::pair<int, int>> regions{{0, N - 1}};
    ProteinFragment fragment(system, regions, info);
    fragment.Initialize();
    const auto &frags = fragment.frags;

    std::vector<int> atomic_numbers(N);
    for (int i = 0; i < N; ++i) {
        atomic_numbers[i] = AtomicNumberFromMass(system.getParticleMass(i), i);
    }

    // 1. 片段数
    const int residues = static_cast<int>(info.residue_names.size()) - 2;
    int mains = 0;
    int overlaps = 0;
    for (const auto &frag : frags) {
        (frag.type == FragmentType::CHAIN_MAIN ? mains : overlaps) += 1;
    }
    Check(mains == residues && overlaps == residues - 1,
          "fragment count: " + std::to_string(mains) + " main, " +
              std::to_string(overlaps) + " overlap for " +
              std::to_string(residues) + " residues");

    // 2. 组成与 kind
    ModelInputBuilder builder;
    builder.Build(frags, atomic_numbers);
    std::vector<double> xyz(3 * static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < 3; ++d) { xyz[3 * i + d] = positions[i][d]; }
    }
    builder.Update(xyz.data());

    const std::map<int, int> caps{{1, 7}, {6, 3}, {7, 1}, {8, 1}};
    bool composition_ok = true;
    std::printf("  %-4s %-8s %5s %5s  %s\n", "frag", "kind", "real", "caps",
                "formula");
    for (std::size_t k = 0; k < frags.size(); ++k) {
        const auto &frag = frags[k];
        const auto begin = builder.input.ptr[k];
        const auto end = builder.input.ptr[k + 1];
        const std::vector<int> z(builder.input.z.begin() + begin,
                                 builder.input.z.begin() + end);
        auto formula = Formula(z);
        std::printf(
            "  %-4zu %-8s %5zu %5lld  %s%s\n", k,
            std::string(AminoName(static_cast<Amino>(frag.kind))).c_str(),
            frag.atoms.size(),
            static_cast<long long>(end - begin) -
                static_cast<long long>(frag.atoms.size()),
            FormulaText(formula).c_str(),
            frag.type == FragmentType::CHAIN_OVERLAP ? "  (-1)" : "");

        auto expected = caps;
        if (frag.type == FragmentType::CHAIN_MAIN) {
            // 中心残基：原子全部在片段中的非封端残基
            std::map<int, int> present;
            for (const int atom : frag.atoms) {
                ++present[info.atom_residue[atom]];
            }
            int center = -1;
            for (const auto &[residue, n] : present) {
                const auto amino =
                    AminoFromResidueName(info.residue_names[residue]);
                const int size = static_cast<int>(
                    std::ranges::count(info.atom_residue, residue));
                if (amino && n == size) {
                    if (center >= 0 || static_cast<int>(*amino) != frag.kind) {
                        center = -2;
                        break;
                    }
                    center = residue;
                }
            }
            if (center < 0) {
                composition_ok = false;
                continue;
            }
            for (int atom = 0; atom < N; ++atom) {
                if (info.atom_residue[atom] == center) {
                    ++expected[atomic_numbers[atom]];
                }
            }
        } else if (frag.kind != static_cast<int>(Amino::ACE_NME)) {
            composition_ok = false;
        }
        if (formula != expected) { composition_ok = false; }
    }
    Check(composition_ok,
          "composition: main = center residue + C3H7NO, overlap = C3H7NO");

    // 3. 几何
    double min_distance = 1e9;
    for (std::size_t k = 0; k < frags.size(); ++k) {
        const auto *p = builder.input.positions.data();
        for (auto a = builder.input.ptr[k]; a < builder.input.ptr[k + 1]; ++a) {
            for (auto b = a + 1; b < builder.input.ptr[k + 1]; ++b) {
                const double dx = p[3 * a] - p[3 * b];
                const double dy = p[3 * a + 1] - p[3 * b + 1];
                const double dz = p[3 * a + 2] - p[3 * b + 2];
                min_distance = std::min(min_distance,
                                        std::sqrt(dx * dx + dy * dy + dz * dz));
            }
        }
    }
    Check(min_distance >= 0.09, "geometry: shortest distance in fragments " +
                                    std::to_string(min_distance) + " nm");

    // 4. 成键项覆盖
    auto graph = BuildBondGraph(system);
    for (int i = 0; i < system.getNumConstraints(); ++i) {
        int a, b;
        double distance;
        system.getConstraintParameters(i, a, b, distance);
        graph[a].push_back(b);
        graph[b].push_back(a);
    }
    std::vector<std::set<int>> members(frags.size());
    for (std::size_t k = 0; k < frags.size(); ++k) {
        members[k].insert(frags[k].atoms.begin(), frags[k].atoms.end());
    }
    auto net_cover = [&](const std::vector<int> &atoms) {
        int net = 0;
        for (std::size_t k = 0; k < frags.size(); ++k) {
            const bool all = std::ranges::all_of(
                atoms, [&](int atom) { return members[k].contains(atom); });
            if (all) {
                net += frags[k].type == FragmentType::CHAIN_OVERLAP ? -1 : 1;
            }
        }
        return net;
    };
    std::array<int, 3> terms{};
    std::array<int, 3> bad{};
    for (int a = 0; a < N; ++a) {
        for (const int b : graph[a]) {
            if (a < b) {
                ++terms[0];
                bad[0] += net_cover({a, b}) != 1;
            }
            for (const int c : graph[b]) {
                if (c == a) { continue; }
                if (a < c) {
                    ++terms[1];
                    bad[1] += net_cover({a, b, c}) != 1;
                }
                for (const int d : graph[c]) {
                    if (d == b || d == a || a > d) { continue; }
                    ++terms[2];
                    bad[2] += net_cover({a, b, c, d}) != 1;
                }
            }
        }
    }
    Check(bad[0] == 0 && bad[1] == 0 && bad[2] == 0,
          "bonded coverage: " + std::to_string(terms[0]) + " bonds, " +
              std::to_string(terms[1]) + " angles, " +
              std::to_string(terms[2]) + " dihedrals, uncovered " +
              std::to_string(bad[0] + bad[1] + bad[2]));

    const long long pairs = static_cast<long long>(N) * (N - 1) / 2;
    std::printf("  pairs: %lld total, %zu left to the force field\n", pairs,
                fragment.nb_i.size());

    // 5. 序列化往返
    const auto back = frag_ser::Deserialize(frag_ser::Serialize(frags));
    bool same = back.size() == frags.size();
    for (std::size_t k = 0; same && k < frags.size(); ++k) {
        same = back[k].type == frags[k].type && back[k].kind == frags[k].kind &&
               back[k].atoms == frags[k].atoms &&
               back[k].addh.size() == frags[k].addh.size();
    }
    Check(same, "serialize round trip");

    if (!xyz_path.empty()) {
        std::ofstream out(xyz_path);
        for (std::size_t k = 0; k < frags.size(); ++k) {
            const auto begin = builder.input.ptr[k];
            const auto end = builder.input.ptr[k + 1];
            out << end - begin << "\nfragment " << k << " "
                << AminoName(static_cast<Amino>(frags[k].kind))
                << (frags[k].type == FragmentType::CHAIN_OVERLAP ? " -1"
                                                                 : " +1")
                << "\n";
            for (auto a = begin; a < end; ++a) {
                out << ElementFromAtomicNumber(builder.input.z[a]);
                for (int d = 0; d < 3; ++d) {
                    out << " " << builder.input.positions[3 * a + d] * 10.0;
                }
                out << "\n";
            }
        }
        std::printf("  fragments written to %s\n", xyz_path.c_str());
    }
}

auto FindAtom(const ProteinResidueInfo &info, const std::string &residue,
              const std::string &atom) -> int {
    for (std::size_t i = 0; i < info.atom_residue.size(); ++i) {
        if (info.residue_names[info.atom_residue[i]] == residue &&
            info.atom_names[i] == atom) {
            return static_cast<int>(i);
        }
    }
    throw std::runtime_error("no atom " + residue + " " + atom);
}

auto Rename(ProteinResidueInfo info, const std::string &from,
            const std::string &to) -> ProteinResidueInfo {
    for (auto &name : info.residue_names) {
        if (name == from) { name = to; }
    }
    return info;
}

// X-H 键从 HarmonicBondForce 移到约束，模拟 shakeH=1 生成的溶质 System
auto MoveHBondsToConstraints(OpenMM::System &system) -> void {
    for (int i = 0; i < system.getNumForces(); ++i) {
        const auto *old = dynamic_cast<const OpenMM::HarmonicBondForce *>(
            &system.getForce(i));
        if (old == nullptr) { continue; }
        auto *kept = new OpenMM::HarmonicBondForce();
        for (int bond = 0; bond < old->getNumBonds(); ++bond) {
            int a, b;
            double length, k;
            old->getBondParameters(bond, a, b, length, k);
            if (IsHeavyAtom(system, a) && IsHeavyAtom(system, b)) {
                kept->addBond(a, b, length, k);
            } else {
                system.addConstraint(a, b, length);
            }
        }
        system.removeForce(i);
        system.addForce(kept);
        return;
    }
}

auto CheckErrors(const std::string &system_path, const ProteinResidueInfo &info)
    -> void {
    const auto loaded = LoadXml<OpenMM::System>(system_path);
    const auto &system = *loaded;
    const int N = system.getNumParticles();
    auto run = [&](const OpenMM::System &sys, const ProteinResidueInfo &res,
                   const std::vector<std::pair<int, int>> &regions) {
        ProteinFragment fragment(sys, regions, res);
        fragment.Initialize();
    };
    const std::vector<std::pair<int, int>> whole{{0, N - 1}};

    ExpectError("uncapped N-terminus", "capped with ACE",
                [&] { run(system, Rename(info, "ACE", "ALA"), whole); });
    ExpectError("uncapped C-terminus", "capped with NME",
                [&] { run(system, Rename(info, "NME", "GLY"), whole); });
    ExpectError("unsupported residue", "unsupported residue HIP",
                [&] { run(system, Rename(info, "HIS", "HIP"), whole); });
    ExpectError("wrong atom count", "atoms, expected",
                [&] { run(system, Rename(info, "SER", "ALA"), whole); });

    {
        const auto copy = LoadXml<OpenMM::System>(system_path);
        auto &sys = *copy;
        const int sg = FindAtom(info, "CYS", "SG");
        const int sd = FindAtom(info, "MET", "SD");
        for (int i = 0; i < sys.getNumForces(); ++i) {
            if (auto *bond = dynamic_cast<OpenMM::HarmonicBondForce *>(
                    &sys.getForce(i))) {
                bond->addBond(sg, sd, 0.2, 1000.0);
            }
        }
        ExpectError("disulfide", "disulfide", [&] { run(sys, info, whole); });
    }

    // region 在残基中间断开
    const int split = FindAtom(info, "TRP", "CB");
    ExpectError("residue split across regions", "split across regions",
                [&] { run(system, info, {{0, split - 1}, {split, N - 1}}); });
    // region 在残基边界断开：两个 region 由肽键相连
    const int boundary = FindAtom(info, "TRP", "N");
    ExpectError("chain split across regions", "crosses regions", [&] {
        run(system, info, {{0, boundary - 1}, {boundary, N - 1}});
    });

    {
        // HAngles 式约束：N...HA 距离约束使 HA 多一个邻居
        const auto copy = LoadXml<OpenMM::System>(system_path);
        auto &sys = *copy;
        sys.addConstraint(FindAtom(info, "ALA", "N"),
                          FindAtom(info, "ALA", "HA"), 0.21);
        ExpectError("angle constraint on hydrogen", "exactly one bond",
                    [&] { run(sys, info, whole); });
    }
}

} // namespace

auto main(int argc, char *argv[]) -> int {
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: %s system.xml state.xml residue-info [out.xyz]\n",
                     argv[0]);
        return 2;
    }
    try {
        const auto system = LoadXml<OpenMM::System>(argv[1]);
        const auto state = LoadXml<OpenMM::State>(argv[2]);
        const auto info =
            ReadProteinResidueInfo(argv[3], system->getNumParticles());
        const std::string xyz = argc > 4 ? argv[4] : "";

        std::printf("== normal system (%d atoms, %zu residues)\n",
                    system->getNumParticles(), info.residue_names.size());
        CheckNormal(*system, state->getPositions(), info, xyz);

        {
            const auto shake = LoadXml<OpenMM::System>(argv[1]);
            MoveHBondsToConstraints(*shake);
            std::printf("== X-H bonds as HBonds constraints (%d constraints)\n",
                        shake->getNumConstraints());
            CheckNormal(*shake, state->getPositions(), info, "");
        }

        std::printf("== error cases\n");
        CheckErrors(argv[1], info);

        // 坐标未按分子展开：TRP 起的原子平移 3 nm，TRP 两侧肽键断开
        {
            const int N = system->getNumParticles();
            ProteinFragment fragment(*system, {{0, N - 1}}, info);
            fragment.Initialize();
            std::vector<int> atomic_numbers(N);
            std::vector<double> xyz(3 * static_cast<std::size_t>(N));
            const int shift_from = FindAtom(info, "TRP", "N");
            for (int i = 0; i < N; ++i) {
                atomic_numbers[i] =
                    AtomicNumberFromMass(system->getParticleMass(i), i);
                for (int d = 0; d < 3; ++d) {
                    xyz[3 * i + d] = state->getPositions()[i][d] +
                                     (d == 0 && i >= shift_from ? 3.0 : 0.0);
                }
            }
            ModelInputBuilder builder;
            builder.Build(fragment.frags, atomic_numbers);
            ExpectError("coordinates not unwrapped", "unwrapped",
                        [&] { builder.Update(xyz.data()); });
        }

        // 多链各自编号：NME 改用 ACE 的残基序号，读入时应报错
        {
            const auto path = std::filesystem::temp_directory_path() /
                              "check-protein-fragment-renumbered.res";
            std::ifstream in(argv[3]);
            std::ofstream out(path);
            for (std::string line; std::getline(in, line);) {
                std::istringstream fields(line);
                std::string atom, residue, name, atom_name;
                if (line.starts_with('#') ||
                    !(fields >> atom >> residue >> name >> atom_name) ||
                    name != "NME") {
                    out << line << '\n';
                } else {
                    out << atom << ' ' << info.residue_ids.front() << ' '
                        << name << ' ' << atom_name << '\n';
                }
            }
            out.close();
            ExpectError("residue number reused", "appears again", [&] {
                (void)ReadProteinResidueInfo(path, system->getNumParticles());
            });
            std::filesystem::remove(path);
        }
    } catch (const std::exception &e) {
        std::printf("[FAIL] unexpected error: %s\n", e.what());
        return 1;
    }

    std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED",
                failures);
    return failures == 0 ? 0 : 1;
}
