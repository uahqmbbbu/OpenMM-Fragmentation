#include <algorithm>
#include <cctype>
#include <stdexcept>

#include "infer/protein_common.h"
#include "unit.h"

namespace protein_infer {

auto ParsePrecision(const std::string &precision, const std::string &who)
    -> c10::ScalarType {
    std::string key = precision;
    std::ranges::transform(key, key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (key == "fp32" || key == "float32") { return c10::ScalarType::Float; }
    if (key == "fp64" || key == "float64") { return c10::ScalarType::Double; }
    throw std::runtime_error(who + ": precision must be fp32 or fp64, got " +
                             precision);
}

auto SpeciesOf(int z) -> int {
    switch (z) {
    case 1: return 0;
    case 6: return 1;
    case 7: return 2;
    case 8: return 3;
    case 16: return 4;
    default: return -1;
    }
}

auto ExpectedAtoms(int kind) -> std::int64_t {
    const auto amino = static_cast<Amino>(kind);
    if (amino == Amino::ACE_NME) { return kCapAtoms; }
    return kAminoResidueAtoms[static_cast<std::size_t>(kind)] + kCapAtoms;
}

auto ModelPath(const std::string &prefix, Amino amino) -> std::string {
    // 子目录名与 Amino 名称相同，只有 ACE_NME 写作 ACE-NME
    const std::string name =
        amino == Amino::ACE_NME ? "ACE-NME" : std::string(AminoName(amino));
    return prefix + "/" + name + "/lammps-infer.pt";
}

auto CheckInput(const ModelInput &input, const std::string &who) -> void {
    if (input.ptr.empty() || input.ptr.front() != 0) {
        throw std::runtime_error(who + ": ptr must start at 0");
    }
    if (input.kind.size() + 1 != input.ptr.size()) {
        throw std::runtime_error(who + ": kind length does not match ptr");
    }
    if (static_cast<std::int64_t>(input.z.size()) != input.ptr.back()) {
        throw std::runtime_error(who + ": z length does not match ptr");
    }
    if (static_cast<std::int64_t>(input.positions.size()) !=
        input.ptr.back() * 3) {
        throw std::runtime_error(who +
                                 ": positions length does not match ptr");
    }
    for (std::size_t frag = 0; frag < input.kind.size(); ++frag) {
        const int kind = input.kind[frag];
        if (kind < 0 || static_cast<std::size_t>(kind) >= kAminoCount) {
            throw std::runtime_error(who + ": fragment " +
                                     std::to_string(frag) +
                                     " has unknown kind " +
                                     std::to_string(kind));
        }
        const auto atoms = input.ptr[frag + 1] - input.ptr[frag];
        if (atoms != ExpectedAtoms(kind)) {
            throw std::runtime_error(
                who + ": fragment " + std::to_string(frag) + " of kind " +
                std::string(AminoName(static_cast<Amino>(kind))) + " has " +
                std::to_string(atoms) + " atoms, expected " +
                std::to_string(ExpectedAtoms(kind)));
        }
    }
}

auto StoreFragment(const ModelInput &input, std::int64_t frag, double energy,
                   const double *forces, ModelOutput &output) -> void {
    const auto index = static_cast<std::size_t>(frag);
    output.energy[index] = energy * unit::EV2KJ;
    const auto values = 3 * (input.ptr[index + 1] - input.ptr[index]);
    std::ranges::transform(
        forces, forces + values, output.forces.begin() + 3 * input.ptr[index],
        [](double f) { return f * unit::EV_ANGSTROM2KJ_NANOMETER; });
}

} // namespace protein_infer
