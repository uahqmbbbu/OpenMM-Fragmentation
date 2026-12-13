// 蛋白片段模型推理（client-protein-torch / client-protein-merged）的检查。
//
// 本程序充当 main 一侧：对测试肽（ACE-KAVYNTWSHLIGFCPQM-NME）分块，经共享
// 内存把片段交给已启动的 client，再按坐标请求能量与力：
//   1. 能量与力有限；总能量与孤立原子能量之和相比在合理范围内（结合能约
//      为 0–2%），各类模型的能量单位（Hartree / eV）若用错会差数十倍
//   2. --write / --compare：保存或比较一次推理的能量与力，用于检查不同
//      batch 下分批与结果回填与片段顺序无关，以及两个 client 结果一致。
//      两者应只差舍入误差：默认按 fp64 比较；--fp32 表示 client 用 fp32 模型，
//      与 fp64 的参考结果比较时放宽到 fp32 的舍入
//   3. --squeeze 系数：首次推理之后，把全部原子向质心按该系数压缩再推理一次，
//      再回到原坐标推理一次。压缩后片段内截断半径内的边数明显增多，超过
//      client-protein-merged 按首次构型定下的边数上限，用来检查溢出后扩大
//      上限、重新录图、重算该步的处理：压缩构型的结果随 --write / --compare
//      写入或比较 <文件>.squeeze，回到原坐标的结果应与首次相同
//   4. --fd 残基名列表：对这些残基的原子逐坐标做有限差分，检查返回的力等于
//      总能量的负梯度，覆盖各模型的力单位与封端 H 的链式法则（需 fp64 模型）。
//      每个坐标要两次完整推理，只取封端方式特殊的残基（ACE、NME 整体并入，
//      GLY 的 CA 带两个 H，PRO 的 N 上沿 N-CD 补 H）
//
// 编译运行见同目录 run.sh。
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <openmm/State.h>
#include <openmm/System.h>
#include <openmm/serialization/XmlSerializer.h>

#include "element.h"
#include "fragment/protein.h"
#include "fragment/serialize.h"
#include "ipc/shm_channel.h"
#include "unit.h"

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

constexpr long kTimeoutMs = 600000;

struct Result {
    double energy{0.0};
    std::vector<double> forces;
};

// 向 client 请求一次能量与力（kJ/mol、kJ/mol/nm）
auto Evaluate(MLPipc::Channel &channel, const std::vector<double> &positions,
              bool want_forces) -> Result {
    MLPipc::server::Request(channel, positions.data(), true, want_forces);
    if (!MLPipc::server::WaitResponse(channel, kTimeoutMs)) {
        throw std::runtime_error("client did not respond: " +
                                 MLPipc::server::FailureReason(channel));
    }
    Result result;
    result.energy = channel.header->energy;
    if (want_forces) {
        result.forces.assign(channel.data, channel.data + positions.size());
    }
    return result;
}

// 孤立原子的能量（Hartree），只用于判断量级
auto AtomEnergy(int z) -> double {
    static const std::map<int, double> table{
        {1, -0.50}, {6, -37.85}, {7, -54.59}, {8, -75.07}, {16, -398.1}};
    return table.at(z);
}

auto AllFinite(const Result &result) -> bool {
    if (!std::isfinite(result.energy)) { return false; }
    for (const double f : result.forces) {
        if (!std::isfinite(f)) { return false; }
    }
    return true;
}

auto WriteResult(const std::string &path, const Result &result) -> void {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&result.energy), sizeof(double));
    out.write(reinterpret_cast<const char *>(result.forces.data()),
              static_cast<std::streamsize>(result.forces.size() *
                                           sizeof(double)));
    if (!out) { throw std::runtime_error("cannot write " + path); }
}

auto ReadResult(const std::string &path, std::size_t size) -> Result {
    std::ifstream in(path, std::ios::binary);
    Result result;
    result.forces.resize(size);
    in.read(reinterpret_cast<char *>(&result.energy), sizeof(double));
    in.read(reinterpret_cast<char *>(result.forces.data()),
            static_cast<std::streamsize>(size * sizeof(double)));
    if (!in) { throw std::runtime_error("cannot read " + path); }
    return result;
}

// 两次推理应只差舍入误差。fp64：能量相对差 1e-12（测试肽约 2e-5 kJ/mol，
// 实测 1e-8 量级），力 1e-6 kJ/mol/nm（实测 1e-11 量级）。fp32：能量相对差
// 5e-7、力为最大力的 1e-3（测试肽约 10 kJ/mol 与 4.5 kJ/mol/nm）；与 fp64
// 参考实测差 1 kJ/mol 与 0.4 kJ/mol/nm 以内，GPU 上累加顺序不定，各次运行
// 不同。力的门槛对 fp64 很紧，能量门槛主要防整体平移（如 GroundEnergy
// 用错），这种错误不改变力
auto CompareResult(const Result &result, const Result &reference, bool fp32,
                   const std::string &label = "same as reference") -> void {
    const double energy_error = std::abs(result.energy - reference.energy);
    double force_error = 0.0;
    double max_force = 0.0;
    for (std::size_t i = 0; i < result.forces.size(); ++i) {
        force_error = std::max(
            force_error, std::abs(result.forces[i] - reference.forces[i]));
        max_force = std::max(max_force, std::abs(reference.forces[i]));
    }
    const double energy_limit =
        (fp32 ? 5e-7 : 1e-12) * std::abs(reference.energy) + 1e-6;
    const double force_limit = fp32 ? 1e-3 * max_force : 1e-6;
    char text[256];
    std::snprintf(text, sizeof(text),
                  "%s: |dE| %.3e kJ/mol (limit %.1e), max |dF| %.3e kJ/mol/nm "
                  "(limit %.1e)",
                  label.c_str(), energy_error, energy_limit, force_error,
                  force_limit);
    Check(energy_error < energy_limit && force_error < force_limit, text);
}

// 所选原子逐坐标中心差分：F = -dE/dx
auto CheckFiniteDifference(MLPipc::Channel &channel,
                           const std::vector<double> &positions,
                           const Result &result, const std::vector<int> &atoms)
    -> void {
    constexpr double step = 1e-5; // nm
    std::vector<double> displaced = positions;
    double max_error = 0.0;
    double max_force = 0.0;
    std::size_t worst = 0;
    std::vector<std::size_t> coordinates;
    for (const int atom : atoms) {
        for (std::size_t d = 0; d < 3; ++d) {
            coordinates.push_back(3 * static_cast<std::size_t>(atom) + d);
        }
    }
    const auto begin = std::chrono::steady_clock::now();
    for (const std::size_t i : coordinates) {
        displaced[i] = positions[i] + step;
        const double plus = Evaluate(channel, displaced, false).energy;
        displaced[i] = positions[i] - step;
        const double minus = Evaluate(channel, displaced, false).energy;
        displaced[i] = positions[i];
        const double numeric = -(plus - minus) / (2.0 * step);
        const double error = std::abs(numeric - result.forces[i]);
        max_force = std::max(max_force, std::abs(result.forces[i]));
        if (error > max_error) {
            max_error = error;
            worst = i;
        }
    }
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - begin)
                               .count();
    std::printf("   %zu inferences, %.3f s each\n", 2 * coordinates.size(),
                seconds / static_cast<double>(2 * coordinates.size()));
    char text[200];
    std::snprintf(text, sizeof(text),
                  "finite difference over %zu coordinates of %zu atoms: max "
                  "|F - F_fd| %.3e kJ/mol/nm (atom %zu), max |F| %.3e",
                  coordinates.size(), atoms.size(), max_error, worst / 3,
                  max_force);
    Check(max_error < 1e-4 * max_force + 1e-3, text);
}

} // namespace

auto main(int argc, char *argv[]) -> int {
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: %s system.xml state.xml residue-info shm-name "
                     "[--write file | --compare file] [--fp32] "
                     "[--squeeze factor] [--fd RES,RES,...]\n",
                     argv[0]);
        return 2;
    }
    std::string write_path;
    std::string compare_path;
    std::set<std::string> fd_residues;
    double squeeze = 0.0;
    bool fp32 = false;
    for (int i = 5; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--write" && i + 1 < argc) {
            write_path = argv[++i];
        } else if (option == "--compare" && i + 1 < argc) {
            compare_path = argv[++i];
        } else if (option == "--fp32") {
            fp32 = true;
        } else if (option == "--squeeze" && i + 1 < argc) {
            squeeze = std::stod(argv[++i]);
        } else if (option == "--fd" && i + 1 < argc) {
            std::stringstream names(argv[++i]);
            for (std::string name; std::getline(names, name, ',');) {
                fd_residues.insert(name);
            }
        } else {
            std::fprintf(stderr, "unknown option %s\n", option.c_str());
            return 2;
        }
    }

    try {
        const auto system = LoadXml<OpenMM::System>(argv[1]);
        const auto state = LoadXml<OpenMM::State>(argv[2]);
        const int N = system->getNumParticles();
        const auto info = ReadProteinResidueInfo(argv[3], N);

        ProteinFragment fragment(*system, {{0, N - 1}}, info);
        fragment.Initialize();
        std::vector<int> atomic_numbers(N);
        for (int i = 0; i < N; ++i) {
            atomic_numbers[i] =
                AtomicNumberFromMass(system->getParticleMass(i), i);
        }
        std::vector<double> positions(3 * static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i) {
            for (int d = 0; d < 3; ++d) {
                positions[3 * i + d] = state->getPositions()[i][d];
            }
        }

        auto channel = MLPipc::server::Create(
            argv[4], static_cast<MLPipc::u32>(N),
            frag_ser::Serialize(fragment.frags), atomic_numbers);
        std::printf("== %d atoms, %zu fragments, waiting for client on %s\n",
                    N, fragment.frags.size(), argv[4]);
        std::fflush(stdout);
        if (!MLPipc::server::WaitClientReady(*channel, kTimeoutMs)) {
            throw std::runtime_error("client did not attach: " +
                                     MLPipc::server::FailureReason(*channel));
        }

        const auto begin = std::chrono::steady_clock::now();
        const auto result = Evaluate(*channel, positions, true);
        const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - begin)
                                   .count();
        std::printf("   MLP energy %.6f kJ/mol (%.6f Eh), %.3f s\n",
                    result.energy, result.energy / unit::HATREE2KJ, seconds);
        // TorchScript 前几次调用会做剖析与优化，之后的耗时才有代表性
        for (int call = 2; call <= 4; ++call) {
            const auto again = std::chrono::steady_clock::now();
            (void)Evaluate(*channel, positions, true);
            std::printf("   call %d: %.3f s\n", call,
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - again)
                            .count());
        }

        Check(AllFinite(result), "energy and forces are finite");

        double atoms_energy = 0.0;
        for (const int z : atomic_numbers) { atoms_energy += AtomEnergy(z); }
        const double ratio = result.energy / unit::HATREE2KJ / atoms_energy;
        char text[160];
        std::snprintf(text, sizeof(text),
                      "energy / isolated-atom sum = %.4f (expect 1.00-1.02)",
                      ratio);
        Check(ratio > 1.0 && ratio < 1.02, text);

        if (!write_path.empty()) {
            WriteResult(write_path, result);
            std::printf("   wrote %s\n", write_path.c_str());
        }
        if (!compare_path.empty()) {
            CompareResult(result,
                          ReadResult(compare_path, result.forces.size()),
                          fp32);
        }
        if (squeeze > 0.0) {
            std::vector<double> squeezed = positions;
            for (int d = 0; d < 3; ++d) {
                double center = 0.0;
                for (int i = 0; i < N; ++i) { center += positions[3 * i + d]; }
                center /= N;
                for (int i = 0; i < N; ++i) {
                    squeezed[3 * i + d] =
                        center + squeeze * (positions[3 * i + d] - center);
                }
            }
            const auto pressed = Evaluate(*channel, squeezed, true);
            std::printf("   squeezed by %.3f: MLP energy %.6f kJ/mol\n",
                        squeeze, pressed.energy);
            Check(AllFinite(pressed),
                  "squeezed energy and forces are finite");
            if (!write_path.empty()) {
                WriteResult(write_path + ".squeeze", pressed);
            }
            if (!compare_path.empty()) {
                CompareResult(pressed,
                              ReadResult(compare_path + ".squeeze",
                                         pressed.forces.size()),
                              fp32, "squeezed, same as reference");
            }
            CompareResult(Evaluate(*channel, positions, true), result, fp32,
                          "back to the original positions, same as before");
        }
        if (!fd_residues.empty()) {
            std::vector<int> atoms;
            for (int i = 0; i < N; ++i) {
                if (fd_residues.contains(
                        info.residue_names[info.atom_residue[i]])) {
                    atoms.push_back(i);
                }
            }
            CheckFiniteDifference(*channel, positions, result, atoms);
        }
    } catch (const std::exception &e) {
        std::printf("[FAIL] unexpected error: %s\n", e.what());
        return 1;
    }

    std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED",
                failures);
    return failures == 0 ? 0 : 1;
}
