#ifndef TOPOLOGY_ELEMENT_H_
#define TOPOLOGY_ELEMENT_H_

// 元素符号与类型映射工具.

#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <string>
#include <vector>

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

// 元素符号 -> 原子序数. 不含占位符 Xx. 程序启动时构造
inline const std::map<std::string, int> Element2TypeMap = {
    {"H", 1},    {"He", 2},   {"Li", 3},   {"Be", 4},   {"B", 5},
    {"C", 6},    {"N", 7},    {"O", 8},    {"F", 9},    {"Ne", 10},
    {"Na", 11},  {"Mg", 12},  {"Al", 13},  {"Si", 14},  {"P", 15},
    {"S", 16},   {"Cl", 17},  {"Ar", 18},  {"K", 19},   {"Ca", 20},
    {"Sc", 21},  {"Ti", 22},  {"V", 23},   {"Cr", 24},  {"Mn", 25},
    {"Fe", 26},  {"Co", 27},  {"Ni", 28},  {"Cu", 29},  {"Zn", 30},
    {"Ga", 31},  {"Ge", 32},  {"As", 33},  {"Se", 34},  {"Br", 35},
    {"Kr", 36},  {"Rb", 37},  {"Sr", 38},  {"Y", 39},   {"Zr", 40},
    {"Nb", 41},  {"Mo", 42},  {"Tc", 43},  {"Ru", 44},  {"Rh", 45},
    {"Pd", 46},  {"Ag", 47},  {"Cd", 48},  {"In", 49},  {"Sn", 50},
    {"Sb", 51},  {"Te", 52},  {"I", 53},   {"Xe", 54},  {"Cs", 55},
    {"Ba", 56},  {"La", 57},  {"Ce", 58},  {"Pr", 59},  {"Nd", 60},
    {"Pm", 61},  {"Sm", 62},  {"Eu", 63},  {"Gd", 64},  {"Tb", 65},
    {"Dy", 66},  {"Ho", 67},  {"Er", 68},  {"Tm", 69},  {"Yb", 70},
    {"Lu", 71},  {"Hf", 72},  {"Ta", 73},  {"W", 74},   {"Re", 75},
    {"Os", 76},  {"Ir", 77},  {"Pt", 78},  {"Au", 79},  {"Hg", 80},
    {"Tl", 81},  {"Pb", 82},  {"Bi", 83},  {"Po", 84},  {"At", 85},
    {"Rn", 86},  {"Fr", 87},  {"Ra", 88},  {"Ac", 89},  {"Th", 90},
    {"Pa", 91},  {"U", 92},   {"Np", 93},  {"Pu", 94},  {"Am", 95},
    {"Cm", 96},  {"Bk", 97},  {"Cf", 98},  {"Es", 99},  {"Fm", 100},
    {"Md", 101}, {"No", 102}, {"Lr", 103}, {"Rf", 104}, {"Db", 105},
    {"Sg", 106}, {"Bh", 107}, {"Hs", 108}, {"Mt", 109}, {"Ds", 110},
    {"Rg", 111}, {"Cn", 112}, {"Nh", 113}, {"Fl", 114}, {"Mc", 115},
    {"Lv", 116}, {"Ts", 117}, {"Og", 118}};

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

#endif // TOPOLOGY_ELEMENT_H_
