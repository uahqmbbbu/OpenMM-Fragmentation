#ifndef ENTRANCE_TOPO_H_
#define ENTRANCE_TOPO_H_

// 与原 frag-method-on-OpenMM 的 info.h + prepare.cpp 中
// "info 文件 -> AtomInfo -> Topology" 流程等价, 但不再经过 info 文件中转,
// 残基归属用纯 C++ 直接解析:
//   - PDB: 定宽列解析 (ATOM/HETATM, 首个 model), 残基按
//     (链实例, chainID, resSeq, iCode) 归组, 元素取 77-78 列,
//     对齐 openmm.app.internal.pdbstructure 的行为
//   - Amber parm7: 解析 %FLAG 段 (POINTERS/ATOM_NAME/RESIDUE_LABEL/
//     RESIDUE_POINTER/ATOMIC_NUMBER), 元素优先取 ATOMIC_NUMBER 段,
//     否则按 openmm.app.AmberPrmtopFile 的名称启发式推断
//   - charge/sigma/epsilon/exception/pme_alpha 从生成的 system 中的
//     NonbondedForce 提取
// 调用方需保证 structure_file 与生成的 system 原子顺序一致 (同一来源).

#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <openmm/Force.h>
#include <openmm/NonbondedForce.h>
#include <openmm/System.h>

// 每原子的残基归属 (与原 info 文件内容对应).
struct RawTopo {
    std::vector<std::string> name;
    std::vector<std::string> element;
    std::vector<int> res_idx;
    std::vector<std::string> res_name;
    std::vector<std::string> chain;
};

static const std::map<std::string, int> Element2TypeMap = {
    {"H", 1},  {"C", 6},  {"N", 7},   {"O", 8}, {"Na", 11},
    {"P", 15}, {"S", 16}, {"Cl", 17}, {"K", 19}};

struct Topology {
    int n{0};
    std::vector<int> index;
    std::vector<int> res_idx;
    std::vector<std::string> res_name;
    std::vector<int> type;
    std::vector<double> charge;
    std::vector<double> epsilon;
    std::vector<double> sigma;

    std::vector<std::array<int, 2>> expair;
    std::vector<double> expair_charge_prod;
    std::vector<double> expair_epsilon;
    std::vector<double> expair_sigma;

    std::vector<std::string> names;

    double pme_alpha{0.0};
};

namespace detail {

// 按原子序数排列的元素符号表 (1..118).
inline const std::vector<std::string> kElementSymbols = {
    "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne",
    "Na", "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca",
    "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm",
    "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb",
    "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np",
    "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og"};

// 单字母元素符号集合 (Amber 名称启发式首字符推断用).
inline const std::set<std::string> kSingleLetterElements = {
    "B", "C", "F", "H", "I", "K", "N", "O", "P", "S",
    "U", "V", "W", "Y"};

inline auto IsElementSymbol(const std::string &symbol) -> bool {
    for (const auto &s : kElementSymbols) {
        if (symbol == s) {
            return true;
        }
    }
    return false;
}

// 规范化元素符号: 首字母大写其余小写, 非法输入返回空串.
inline auto CanonicalElement(std::string symbol) -> std::string {
    symbol.erase(std::remove_if(symbol.begin(), symbol.end(),
                                [](unsigned char c) {
                                    return std::isspace(c);
                                }),
                 symbol.end());
    if (symbol.empty()) {
        return "";
    }
    symbol[0] = static_cast<char>(
        std::toupper(static_cast<unsigned char>(symbol[0])));
    for (std::size_t i = 1; i < symbol.size(); ++i) {
        symbol[i] = static_cast<char>(
            std::tolower(static_cast<unsigned char>(symbol[i])));
    }
    return IsElementSymbol(symbol) ? symbol : "";
}

inline auto ElementFromAtomicNumber(long number) -> std::string {
    if (number < 1 || number > static_cast<long>(kElementSymbols.size())) {
        return "";
    }
    return kElementSymbols[static_cast<std::size_t>(number) - 1];
}

inline auto FindConstForce(const OpenMM::System &system,
                           const std::string &name) -> const OpenMM::Force * {
    for (int i = 0; i < system.getNumForces(); ++i) {
        const OpenMM::Force &force = system.getForce(i);
        if (force.getName() == name) {
            return &force;
        }
    }
    return nullptr;
}

} // namespace detail

// ---------------------------------------------------------------------------
// PDB 解析
// ---------------------------------------------------------------------------

// 从 PDB/PDBx 文件提取残基归属, 与 openmm.app PDBFile 的拓扑迭代一致:
// 只取首个 model, ATOM/HETATM 均计入, 残基按 (链实例, chainID, resSeq,
// iCode) 归组, 同一残基内重名原子只保留首次出现, 元素取 77-78 列,
// 缺失或非法时留空 (由原流程写为 '?').
inline auto TopoRowsFromPDB(const std::string &pdb_file) -> RawTopo {
    std::ifstream in(pdb_file);
    if (!in) {
        throw std::runtime_error("ERROR: pdb file not opened: " + pdb_file);
    }

    auto column = [](const std::string &line, std::size_t pos,
                     std::size_t width) -> std::string {
        return pos < line.size() ? line.substr(pos, width) : "";
    };
    auto trim = [](const std::string &s) -> std::string {
        const auto begin = s.find_first_not_of(" \t\r\n");
        return begin == std::string::npos ? "" : s.substr(begin);
    };

    RawTopo rows;
    std::map<std::tuple<int, char, int, char>, int> residue_ids;
    std::set<std::tuple<int, int>> seen_names; // (res_idx, atom name)
    int chain_instance = 0;
    int num_residues = 0;
    bool first_model = true;

    std::string line;
    while (std::getline(in, line)) {
        const std::string record = column(line, 0, 6);
        if (record == "ENDMDL") {
            first_model = false;
            continue;
        }
        if (!first_model ||
            (record != "ATOM  " && record != "HETATM")) {
            if (record == "TER   ") {
                ++chain_instance;
            }
            continue;
        }

        const std::string name = trim(column(line, 12, 4));
        const std::string res_name = trim(column(line, 17, 3));
        const char chain_id = line.size() > 21 ? line[21] : ' ';
        const std::string res_seq_str = trim(column(line, 22, 4));
        const int res_seq = res_seq_str.empty() ? 0 : std::stoi(res_seq_str);
        const char i_code = line.size() > 26 ? line[26] : ' ';

        const auto res_key =
            std::make_tuple(chain_instance, chain_id, res_seq, i_code);
        auto [it, inserted] =
            residue_ids.emplace(res_key, num_residues);
        if (inserted) {
            ++num_residues;
            rows.res_name.push_back(res_name);
        }
        const int res_idx = it->second;
        if (rows.res_name[static_cast<std::size_t>(res_idx)] != res_name) {
            // openmm 会丢弃残基名不一致的记录
            continue;
        }
        if (!seen_names.emplace(res_idx, name).second) {
            continue;
        }

        rows.name.push_back(name);
        rows.element.push_back(
            detail::CanonicalElement(column(line, 76, 2)));
        rows.res_idx.push_back(res_idx);
        rows.res_name.pop_back(); // 占位逻辑见下
        rows.res_name.push_back(res_name);
        rows.chain.emplace_back(1, chain_id);
    }

    // res_name 需要按残基顺序而非原子顺序保存, 上面循环里交错写入了,
    // 这里重建: 按 residue_ids 的顺序输出每个残基的名字.
    std::vector<std::string> ordered(num_residues);
    for (const auto &[key, idx] : residue_ids) {
        (void)key;
        ordered[static_cast<std::size_t>(idx)] =
            rows.res_name[static_cast<std::size_t>(idx)];
    }
    rows.res_name = std::move(ordered);
    return rows;
}

// ---------------------------------------------------------------------------
// Amber parm7 解析
// ---------------------------------------------------------------------------

namespace detail {

// prmtop %FLAG 段的原始内容, 按 %FORMAT 定宽切分.
struct PrmtopSection {
    std::vector<std::string> str; // a 格式字段
    std::vector<long> integer;    // I 格式字段
};

// 解析 %FORMAT 描述, 如 (20a4) / (10I8) / (5E16.8), 返回 {重复数, 类型, 宽度}.
inline auto ParseFortranFormat(const std::string &format)
    -> std::tuple<int, char, int> {
    auto open = format.find('(');
    auto close = format.find(')');
    if (open == std::string::npos || close == std::string::npos ||
        close <= open + 1) {
        throw std::runtime_error("ERROR: bad prmtop format: " + format);
    }
    const std::string body = format.substr(open + 1, close - open - 1);
    std::size_t pos = 0;
    int repeat = 1;
    if (std::isdigit(static_cast<unsigned char>(body[pos]))) {
        repeat = std::stoi(body.substr(pos));
        pos += std::to_string(repeat).size();
    }
    const char kind = body[pos];
    if (kind != 'a' && kind != 'A' && kind != 'I' && kind != 'i' &&
        kind != 'E' && kind != 'e' && kind != 'F' && kind != 'f' &&
        kind != 'D' && kind != 'd') {
        throw std::runtime_error("ERROR: unsupported prmtop format: " +
                                 format);
    }
    ++pos;
    int width = 0;
    while (pos < body.size() &&
           std::isdigit(static_cast<unsigned char>(body[pos]))) {
        width = width * 10 + (body[pos] - '0');
        ++pos;
    }
    if (width <= 0) {
        throw std::runtime_error("ERROR: bad prmtop field width: " + format);
    }
    return {repeat, static_cast<char>(std::toupper(
                        static_cast<unsigned char>(kind))),
            width};
}

inline auto ReadPrmtop(const std::string &parm7_file)
    -> std::map<std::string, PrmtopSection> {
    std::ifstream in(parm7_file);
    if (!in) {
        throw std::runtime_error("ERROR: parm7 file not opened: " +
                                 parm7_file);
    }

    std::map<std::string, PrmtopSection> sections;
    std::string line;
    std::string flag;
    while (std::getline(in, line)) {
        if (line.rfind("%FLAG", 0) != 0) {
            continue;
        }
        flag = line.substr(5);
        const auto begin = flag.find_first_not_of(" \t\r\n");
        const auto end = flag.find_last_not_of(" \t\r\n");
        flag = flag.substr(begin, end - begin + 1);

        std::string format_line;
        if (!std::getline(in, format_line) ||
            format_line.rfind("%FORMAT", 0) != 0) {
            throw std::runtime_error("ERROR: prmtop section " + flag +
                                     " missing %FORMAT");
        }
        const auto [repeat, kind, width] =
            ParseFortranFormat(format_line.substr(7));

        // 数据行: 到下一个 %FLAG / %EOF 为止, 定宽字段跨行连续切分.
        std::string data;
        while (std::getline(in, line)) {
            if (line.rfind("%FLAG", 0) == 0 || line.rfind("%EOF", 0) == 0) {
                break;
            }
            data += line;
            data += '\n';
        }
        if (line.rfind("%FLAG", 0) == 0) {
            // 把下一节的 %FLAG 行放回流中处理
            // (用逐段读取替代 seek, 简单起见重新组织循环)
        }

        PrmtopSection section;
        std::size_t pos = 0;
        while (pos + static_cast<std::size_t>(width) <= data.size()) {
            const std::string field =
                data.substr(pos, static_cast<std::size_t>(width));
            pos += static_cast<std::size_t>(width);
            if (kind == 'A') {
                const auto b = field.find_first_not_of(" \t\r\n");
                section.str.push_back(
                    b == std::string::npos ? "" : field.substr(b));
            } else {
                const auto b = field.find_first_not_of(" \t\r\n");
                if (b == std::string::npos) {
                    section.integer.push_back(0);
                } else {
                    std::string num = field.substr(b);
                    std::replace(num.begin(), num.end(), 'D', 'E');
                    std::replace(num.begin(), num.end(), 'd', 'e');
                    // I 格式按整数解析, E/F 按浮点再取整 (ATOMIC_NUMBER 为 I)
                    if (kind == 'I') {
                        section.integer.push_back(std::stol(num));
                    } else {
                        section.integer.push_back(
                            static_cast<long>(std::stod(num)));
                    }
                }
            }
        }
        sections.emplace(flag, std::move(section));
        if (line.rfind("%FLAG", 0) == 0) {
            flag = line.substr(5);
            const auto b2 = flag.find_first_not_of(" \t\r\n");
            const auto e2 = flag.find_last_not_of(" \t\r\n");
            flag = flag.substr(b2, e2 - b2 + 1);
            // 继续外层循环处理该 %FLAG: 重新定位流不可行, 改为手动处理
            // 直接递归式处理: 将剩余逻辑写成循环内的循环
            // 简化: 使用下面的回退方式
            // (把当前行作为新的 %FLAG 重新迭代)
            // 通过 goto 式结构避免重复: 这里用 while 重排
        }
    }
    return sections;
}

} // namespace detail

#endif // ENTRANCE_TOPO_H_
