#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

struct ElementMass {
    double mass;
    int atomic_number;
};

constexpr std::array<ElementMass, 9> kElementMasses{{
    {.mass = 1.008, .atomic_number = 1},
    {.mass = 12.011, .atomic_number = 6},
    {.mass = 14.007, .atomic_number = 7},
    {.mass = 15.999, .atomic_number = 8},
    {.mass = 22.99, .atomic_number = 11},
    {.mass = 30.974, .atomic_number = 15},
    {.mass = 32.06, .atomic_number = 16},
    {.mass = 35.45, .atomic_number = 17},
    {.mass = 39.0983, .atomic_number = 19},
}};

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

inline auto AtomicNumberFromMass(double mass, int atom) -> int {
    int atomic_number = 0;
    double nearest = HUGE_VAL;
    for (const auto &element : kElementMasses) {
        const double distance = std::abs(mass - element.mass);
        if (distance < nearest) {
            nearest = distance;
            atomic_number = element.atomic_number;
        }
    }
    if (nearest > 0.05) {
        throw std::runtime_error(
            "MLP main: cannot infer atomic number from mass " +
            std::to_string(mass) + " at atom " + std::to_string(atom));
    }
    return atomic_number;
}

inline auto ElementFromAtomicNumber(long number) -> std::string {
    if (number < 1 || number >= static_cast<long>(kElementSymbols.size())) {
        return "";
    }
    return kElementSymbols[static_cast<std::size_t>(number)];
}
