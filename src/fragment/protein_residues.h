#pragma once

// 蛋白残基类型与残基信息文件。main 和 client 共用：main 按它分块，client
// 按 Amino 名称加载各残基类型的模型（模型前缀 + 名称 + .pt）。

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// 每种 Amino 对应一个模型；ACE_NME 是 N-甲基乙酰胺（重叠片段）
#define AMINO_LIST(V)                                                          \
    V(ACE_NME)                                                                 \
    V(ALA)                                                                     \
    V(ARG)                                                                     \
    V(ASN)                                                                     \
    V(ASP)                                                                     \
    V(CYS)                                                                     \
    V(GLN)                                                                     \
    V(GLU)                                                                     \
    V(GLY)                                                                     \
    V(HIS)                                                                     \
    V(ILE)                                                                     \
    V(LEU)                                                                     \
    V(LYS)                                                                     \
    V(MET)                                                                     \
    V(PHE)                                                                     \
    V(PRO)                                                                     \
    V(SER)                                                                     \
    V(THR)                                                                     \
    V(TRP)                                                                     \
    V(TYR)                                                                     \
    V(VAL)

enum class Amino : std::uint8_t {
#define AMINO_AS_ENUM(name) name,
    AMINO_LIST(AMINO_AS_ENUM)
#undef AMINO_AS_ENUM
};

inline constexpr std::array kAminoNames = {
#define AMINO_AS_STRING(name) std::string_view{#name},
    AMINO_LIST(AMINO_AS_STRING)
#undef AMINO_AS_STRING
};

inline constexpr std::size_t kAminoCount = kAminoNames.size();

// 链中残基自身的原子数（不含封端），即模型训练所用的质子化态：
// ASP/GLU 去质子化，LYS/ARG 质子化，HIS 为中性（HID 或 HIE），CYS 带 HG。
// ACE_NME 一栏是 ACE 与 NME 封端残基各自的原子数。
inline constexpr std::array<int, kAminoCount> kAminoResidueAtoms = {
    6,  // ACE / NME
    10, // ALA
    24, // ARG
    14, // ASN
    12, // ASP
    11, // CYS
    17, // GLN
    15, // GLU
    7,  // GLY
    17, // HIS
    19, // ILE
    19, // LEU
    22, // LYS
    17, // MET
    20, // PHE
    14, // PRO
    11, // SER
    14, // THR
    24, // TRP
    21, // TYR
    16, // VAL
};

// 封端（ACE 一侧 6 个原子，NME 一侧 6 个原子）合计
inline constexpr int kCapAtoms = 12;

[[nodiscard]] inline auto AminoName(Amino amino) -> std::string_view {
    return kAminoNames[static_cast<std::size_t>(amino)];
}

// 链中残基名到 Amino。ACE、NME 不在此列，由调用方单独识别；
// HID/HIE 合并为 HIS。未列出的名称（HIP、CYX、ASH 等）不支持。
[[nodiscard]] inline auto AminoFromResidueName(std::string_view name)
    -> std::optional<Amino> {
    if (name == "HID" || name == "HIE") { return Amino::HIS; }
    for (std::size_t i = 1; i < kAminoCount; ++i) {
        if (kAminoNames[i] == name) { return static_cast<Amino>(i); }
    }
    return std::nullopt;
}

// 残基信息文件：prepare_system.py --residue-info 生成，每个溶质原子一行
//   原子序号 残基序号 残基名 原子名
// 原子序号从 0 起，按溶质 System 的顺序；残基序号只用于区分残基，须在整个
// 溶质内唯一（多链时不能每条链各自从 1 编号），同一残基的原子须连续排列。
// '#' 开头的行为注释。
struct ProteinResidueInfo {
    std::vector<int> atom_residue;          // 原子 -> 残基（紧凑序号）
    std::vector<std::string> atom_names;    // 原子名，仅用于报错
    std::vector<std::string> residue_names; // 残基名
    std::vector<int> residue_ids;           // 文件中的残基序号，仅用于报错

    // 报错用的残基描述，如 "HIS 9"
    [[nodiscard]] auto Describe(int residue) const -> std::string {
        return residue_names[residue] + " " +
               std::to_string(residue_ids[residue]);
    }
};

inline auto ReadProteinResidueInfo(const std::string &path, int num_atoms)
    -> ProteinResidueInfo {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("cannot open protein residue info: " + path);
    }

    ProteinResidueInfo info;
    std::map<int, int> compact;
    std::string line;
    int line_number = 0;
    while (std::getline(file, line)) {
        ++line_number;
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') { continue; }

        std::istringstream fields(line);
        int atom = -1;
        int residue_id = -1;
        std::string residue_name;
        std::string atom_name;
        if (!(fields >> atom >> residue_id >> residue_name >> atom_name)) {
            throw std::runtime_error("bad line " + std::to_string(line_number) +
                                     " in protein residue info " + path);
        }
        if (atom != static_cast<int>(info.atom_residue.size())) {
            throw std::runtime_error("protein residue info " + path + " line " +
                                     std::to_string(line_number) +
                                     ": atoms must be listed in order from 0");
        }

        const auto [it, inserted] = compact.try_emplace(
            residue_id, static_cast<int>(info.residue_names.size()));
        // 残基序号在其他残基之后再次出现：多半是多条链各自编号
        if (!inserted && it->second != info.atom_residue.back()) {
            throw std::runtime_error(
                "protein residue info " + path + " line " +
                std::to_string(line_number) + ": residue " +
                std::to_string(residue_id) +
                " appears again after other residues; residue numbers must "
                "be unique across chains and atoms of a residue contiguous");
        }
        if (inserted) {
            info.residue_names.push_back(residue_name);
            info.residue_ids.push_back(residue_id);
        } else if (info.residue_names[it->second] != residue_name) {
            throw std::runtime_error("protein residue info " + path + " line " +
                                     std::to_string(line_number) +
                                     ": residue " + std::to_string(residue_id) +
                                     " has two names");
        }
        info.atom_residue.push_back(it->second);
        info.atom_names.push_back(atom_name);
    }

    if (static_cast<int>(info.atom_residue.size()) != num_atoms) {
        throw std::runtime_error("protein residue info " + path + " lists " +
                                 std::to_string(info.atom_residue.size()) +
                                 " atoms, but the solute System has " +
                                 std::to_string(num_atoms));
    }
    return info;
}
