#pragma once
#ifndef UNIT_H_
#define UNIT_H_

namespace unit {

// 物理常数
constexpr double CONST_AVOGADRO = 6.02214076e23; // mol^-1

// 长度
constexpr double BOHR2ANGSTROM = 0.529177210544;
constexpr double ANGSTROM2BOHR = 1.0 / BOHR2ANGSTROM;

constexpr double NANOMETER2ANGSTROM = 10.0000000;
constexpr double ANGSTROM2NANOMETER = 0.1000000;

constexpr double BOHR2NANOMETER = BOHR2ANGSTROM * ANGSTROM2NANOMETER;
constexpr double NANOMETER2BOHR = NANOMETER2ANGSTROM * ANGSTROM2BOHR;

constexpr double CENTIMETER2NANOMETER = 1e7;
constexpr double NANOMETER2CENTIMETER = 1 / CENTIMETER2NANOMETER;

// 能量单位
constexpr double HATREE2J = 4.3597447222060e-18;
constexpr double EV2J = 1.602176634e-19;
constexpr double KCAL2KJ = 4.184;

constexpr double HATREE2EV = 27.211386245981;
constexpr double EV2HATREE = 1.0 / HATREE2EV;

constexpr double HATREE2KJ = HATREE2J * CONST_AVOGADRO / 1000;
constexpr double EV2KJ = EV2J * CONST_AVOGADRO / 1000;

constexpr double HATREE2KCAL = HATREE2KJ / KCAL2KJ;
constexpr double EV2KCAL = EV2KJ / KCAL2KJ;

// 力单位: Hatree/Bohr
constexpr double HATREE_BOHR2EV_ANGSTROM = HATREE2EV / BOHR2ANGSTROM;
constexpr double HATREE_BOHR2KCAL_ANGSTROM = HATREE2KCAL / BOHR2ANGSTROM;

constexpr double EV_ANGSTROM2HATREE_BOHR = EV2HATREE * BOHR2ANGSTROM;
constexpr double EV_ANGSTROM2KJ_NANOMETER = EV2KJ * NANOMETER2ANGSTROM;
constexpr double EV_ANGSTROM2KCAL_ANGSTROM = EV2KCAL;

constexpr double KJ_NANOMETER2EV_ANGSTROM = 1 / EV_ANGSTROM2KJ_NANOMETER;
} // namespace unit

#endif // UNIT_H_
