#ifndef ENTRANCE_ELEMENT_H_
#define ENTRANCE_ELEMENT_H_

// 元素符号与类型映射工具.

#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <string>
#include <vector>

// 元素符号 -> 类型序号 映射.
static const std::map<std::string, int> Element2TypeMap = {
    {"H", 1},  {"C", 6},  {"N", 7},   {"O", 8}, {"Na", 11},
    {"P", 15}, {"S", 16}, {"Cl", 17}, {"K", 19}};

// 元素符号表, 下标即原子序数: 下标 0 为占位符 "Xx", 1..118 对应 H..Og.
inline const std::vector<std::string> kElementSymbols = {
    "Xx", "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na",
    "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",
    "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag",
    "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr",
    "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi",
    "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am",
    "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh",
    "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};

// 单字母元素符号集合 (Amber 名称启发式首字符推断用).
inline const std::set<std::string> kSingleLetterElements = {
    "B", "C", "F", "H", "I", "K", "N", "O", "P", "S", "U", "V", "W", "Y"};

inline auto IsElementSymbol(const std::string &symbol) -> bool {
    if (symbol == "Xx") return false;
    return std::find(kElementSymbols.begin(), kElementSymbols.end(), symbol) !=
           kElementSymbols.end();
}

// 规范化元素符号: 去空白, 首字母大写其余小写, 非法输入返回空串.
inline auto CanonicalElement(std::string symbol) -> std::string {
    symbol.erase(
        std::remove_if(symbol.begin(), symbol.end(),
                       [](unsigned char c) { return std::isspace(c) != 0; }),
        symbol.end());
    if (symbol.empty()) { return ""; }
    symbol[0] =
        static_cast<char>(std::toupper(static_cast<unsigned char>(symbol[0])));
    for (std::size_t i = 1; i < symbol.size(); ++i) {
        symbol[i] = static_cast<char>(
            std::tolower(static_cast<unsigned char>(symbol[i])));
    }
    return IsElementSymbol(symbol) ? symbol : "";
}

inline auto ElementFromAtomicNumber(long number) -> std::string {
    if (number < 1 || number >= static_cast<long>(kElementSymbols.size())) {
        return "";
    }
    return kElementSymbols[static_cast<std::size_t>(number)];
}

// 与 openmm.app.AmberPrmtopFile 的元素推断一致 (无 ATOMIC_NUMBER 段时).
inline auto AmberElementFromName(const std::string &atom_name) -> std::string {
    std::string upper = atom_name;
    std::transform(upper.begin(), upper.end(), upper.begin(),
                   [](unsigned char c) { return std::toupper(c); });
    if (upper.rfind("CL", 0) == 0) { return "Cl"; }
    if (upper.rfind("NA", 0) == 0) { return "Na"; }
    if (upper.rfind("MG", 0) == 0) { return "Mg"; }
    if (upper.rfind("ZN", 0) == 0) { return "Zn"; }
    const auto first = atom_name.find_first_not_of(" \t");
    if (first == std::string::npos) { return ""; }
    const std::string symbol(
        1, static_cast<char>(
               std::toupper(static_cast<unsigned char>(atom_name[first]))));
    return kSingleLetterElements.count(symbol) > 0 ? symbol : "";
}

#endif // ENTRANCE_ELEMENT_H_
