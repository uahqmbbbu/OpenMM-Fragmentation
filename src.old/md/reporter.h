#pragma once
// 步日志与 restart state. 能量以 Hartree 打印, 温度由动能和自由度估算.

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

#include "unit.h"

#include <openmm/State.h>
#include <openmm/System.h>
#include <openmm/serialization/XmlSerializer.h>

namespace reporter {

inline auto Log(const OpenMM::State &state, const OpenMM::System &system,
                int step, double cost, double mass) -> std::string {
    std::ostringstream oss;

    const double ep = state.getPotentialEnergy() / unit::HATREE2KJ;
    const double ek = state.getKineticEnergy() / unit::HATREE2KJ;
    const double et = ep + ek;

    const int degrees_freedom =
        system.getNumParticles() * 3 - system.getNumConstraints();
    const double temperature = degrees_freedom > 0
                                   ? (2.0 * state.getKineticEnergy() * 1000.0) /
                                         (degrees_freedom * 8.3144621)
                                   : 0.0;

    const double volume = state.getPeriodicBoxVolume();
    const double density =
        volume > 0.0 ? mass / unit::CONST_AVOGADRO /
                           (volume * std::pow(unit::NANOMETER2CENTIMETER, 3))
                     : 0.0;

    oss << std::fixed;
    oss << std::left << std::setw(7) << "Step" << std::right << std::setw(15)
        << step << " " << std::setw(7) << " ";
    oss << std::left << std::setw(7) << "Time" << std::right << std::setw(15)
        << std::setprecision(4) << state.getTime() << " " << std::left
        << std::setw(7) << "ps";
    oss << std::left << std::setw(7) << "Cost" << std::right << std::setw(15)
        << std::setprecision(2) << cost << " " << std::left << std::setw(7)
        << "seconds"
        << "\n";

    oss << std::left << std::setw(7) << "Ek" << std::right << std::setw(15)
        << std::setprecision(7) << ek << " " << std::left << std::setw(7)
        << "Eh";
    oss << std::left << std::setw(7) << "Ep" << std::right << std::setw(15)
        << std::setprecision(7) << ep << " " << std::left << std::setw(7)
        << "Eh";
    oss << std::left << std::setw(7) << "Et" << std::right << std::setw(15)
        << std::setprecision(7) << et << " " << std::left << std::setw(7)
        << "Eh"
        << "\n";
    oss << std::left << std::setw(7) << "Temp" << std::right << std::setw(15)
        << std::setprecision(7) << temperature << " " << std::left
        << std::setw(7) << "K";
    oss << std::left << std::setw(7) << "Volume" << std::right << std::setw(15)
        << std::setprecision(7) << volume << " " << std::left << std::setw(7)
        << "nm^3";
    oss << std::left << std::setw(7) << "Density" << std::right << std::setw(15)
        << std::setprecision(7) << density << " " << std::left << std::setw(7)
        << "g*cm-3"
        << "\n";

    return oss.str();
}

inline auto Restart(const OpenMM::State *state, const std::string &restart)
    -> void {
    if (restart.empty()) { return; }
    std::ofstream res(restart);
    if (!res) {
        throw std::runtime_error("ERROR: restart file not opened: " + restart);
    }
    OpenMM::XmlSerializer::serialize(state, "Restart State", res);
}

} // namespace reporter
