#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "infer/input_builder.h"

namespace {

// 成键原子的最大允许距离，nm；片段中最长的 C-S、P-O 键不到 0.2 nm
constexpr double kMaxBondDistance = 0.3;
constexpr double kMaxBondDistanceSquared = kMaxBondDistance * kMaxBondDistance;

auto UnwrapError(const std::string &what) -> std::runtime_error {
    return std::runtime_error(
        "ModelInputBuilder: " + what + " (more than " +
        std::to_string(kMaxBondDistance) +
        " nm); the coordinates may not be unwrapped across periodic "
        "boundaries");
}

// 链片段的真实原子经共价键相连：以 kMaxBondDistance 判断相邻，从第一个原子
// 出发应能到达全部原子。坐标未按分子展开时链在周期边界处断开，一部分原子
// 平移了一个盒长，到达不了；只有成键原子相距过远才会断开，正常构象不会误报
auto IsConnected(const double *xyz, std::size_t count) -> bool {
    std::vector<char> reached(count, 0);
    std::vector<std::size_t> stack{0};
    reached[0] = 1;
    std::size_t found = 1;
    while (!stack.empty() && found < count) {
        const std::size_t a = stack.back();
        stack.pop_back();
        for (std::size_t b = 0; b < count; ++b) {
            if (reached[b] != 0) { continue; }
            const double dx = xyz[3 * b] - xyz[3 * a];
            const double dy = xyz[3 * b + 1] - xyz[3 * a + 1];
            const double dz = xyz[3 * b + 2] - xyz[3 * a + 2];
            if (dx * dx + dy * dy + dz * dz < kMaxBondDistanceSquared) {
                reached[b] = 1;
                ++found;
                stack.push_back(b);
            }
        }
    }
    return found == count;
}

auto ReadXYZ(const double *positions, int atom) -> std::array<double, 3> {
    const auto offset = 3 * static_cast<std::size_t>(atom);
    return {positions[offset], positions[offset + 1], positions[offset + 2]};
}

auto AddForce(double *forces, int atom, double x, double y, double z) -> void {
    const auto offset = 3 * static_cast<std::size_t>(atom);
    forces[offset] += x;
    forces[offset + 1] += y;
    forces[offset + 2] += z;
}

} // namespace

auto ModelInputBuilder::Build(const std::vector<FragUnit> &frags,
                              const std::vector<int> &atomic_numbers) -> void {
    input.ptr.clear();
    input.kind.clear();
    input.z.clear();
    input.positions.clear();
    mfrags.clear();
    num_atoms = atomic_numbers.size();
    input.ptr.push_back(0);
    mfrags.reserve(frags.size());

    for (const auto &unit : frags) {
        if (unit.atoms.empty()) {
            throw std::runtime_error("ModelInputBuilder: empty fragment");
        }

        ModelFrag mfrag;
        mfrag.sign = unit.type == FragmentType::CHAIN_OVERLAP ? -1 : 1;
        mfrag.chain = unit.type == FragmentType::CHAIN_MAIN ||
                      unit.type == FragmentType::CHAIN_OVERLAP;
        mfrag.atom_begin = input.ptr.back();
        mfrag.atoms = unit.atoms;
        int local = 0;

        for (const int atom : unit.atoms) {
            if (atom < 0 || static_cast<std::size_t>(atom) >= num_atoms) {
                throw std::runtime_error(
                    "ModelInputBuilder: fragment atom index is out of range");
            }
            input.z.push_back(atomic_numbers[atom]);
            ++local;
        }
        for (const auto &cap : unit.addh) {
            for (const int con : cap.con) {
                mfrag.caps.push_back(ModelCapH{.root = cap.root,
                                               .con = con,
                                               .length = cap.blength,
                                               .local = local});
                input.z.push_back(1);
                ++local;
            }
        }
        input.ptr.push_back(input.ptr.back() + local);
        input.kind.push_back(unit.kind);
        mfrags.push_back(std::move(mfrag));
    }
    input.positions.assign(3 * input.z.size(), 0.0);
}

auto ModelInputBuilder::Update(const double *positions) -> void {
    for (std::size_t index = 0; index < mfrags.size(); ++index) {
        const auto &mfrag = mfrags[index];
        double *destination = input.positions.data() + 3 * mfrag.atom_begin;
        for (const int atom : mfrag.atoms) {
            const auto xyz = ReadXYZ(positions, atom);
            destination[0] = xyz[0];
            destination[1] = xyz[1];
            destination[2] = xyz[2];
            destination += 3;
        }
        if (mfrag.chain &&
            !IsConnected(input.positions.data() + 3 * mfrag.atom_begin,
                         mfrag.atoms.size())) {
            throw UnwrapError("atoms of fragment " + std::to_string(index) +
                              " are not connected by bonded distances");
        }
        for (const auto &cap : mfrag.caps) {
            const auto root = ReadXYZ(positions, cap.root);
            const auto con = ReadXYZ(positions, cap.con);
            const double dx = con[0] - root[0];
            const double dy = con[1] - root[1];
            const double dz = con[2] - root[2];
            const double distance = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(distance > 0.0)) {
                throw std::runtime_error(
                    "ModelInputBuilder: cap hydrogen anchors coincide");
            }
            // 封端 H 的两个锚点是成键原子，相距过远时封端 H 会被放到错误位置
            if (distance > kMaxBondDistance) {
                throw UnwrapError("cap hydrogen anchors " +
                                  std::to_string(cap.root) + " and " +
                                  std::to_string(cap.con) + " are " +
                                  std::to_string(distance) + " nm apart");
            }
            const double scale = cap.length / distance;
            destination[0] = root[0] + dx * scale;
            destination[1] = root[1] + dy * scale;
            destination[2] = root[2] + dz * scale;
            destination += 3;
        }
    }
}

auto CombineFragmentOutput(const ModelInputBuilder &builder,
                           const ModelOutput &output, const double *positions,
                           bool want_forces, double *forces) -> double {
    if (output.energy.size() != builder.mfrags.size() ||
        output.forces.size() != builder.input.positions.size()) {
        throw std::runtime_error(
            "CombineFragmentOutput: model output size does not match input");
    }

    double energy = 0.0;
    if (want_forces) {
        if (forces == nullptr) {
            throw std::runtime_error(
                "CombineFragmentOutput: null force output");
        }
        std::fill(forces, forces + 3 * builder.num_atoms, 0.0);
    }

    for (std::size_t index = 0; index < builder.mfrags.size(); ++index) {
        const auto &mfrag = builder.mfrags[index];
        const double factor = mfrag.sign;
        energy += factor * output.energy[index];
        if (!want_forces) { continue; }

        const double *fragment_forces =
            output.forces.data() + 3 * mfrag.atom_begin;
        for (std::size_t atom = 0; atom < mfrag.atoms.size(); ++atom) {
            AddForce(forces, mfrag.atoms[atom],
                     factor * fragment_forces[3 * atom],
                     factor * fragment_forces[3 * atom + 1],
                     factor * fragment_forces[3 * atom + 2]);
        }

        for (const auto &cap : mfrag.caps) {
            const auto root = ReadXYZ(positions, cap.root);
            const auto con = ReadXYZ(positions, cap.con);
            const double dx = con[0] - root[0];
            const double dy = con[1] - root[1];
            const double dz = con[2] - root[2];
            const double distance = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double ux = dx / distance;
            const double uy = dy / distance;
            const double uz = dz / distance;
            const double *cap_force =
                fragment_forces + 3 * static_cast<std::ptrdiff_t>(cap.local);
            const double fx = factor * cap_force[0];
            const double fy = factor * cap_force[1];
            const double fz = factor * cap_force[2];
            const double projection = ux * fx + uy * fy + uz * fz;
            const double scale = cap.length / distance;
            const double tx = scale * (fx - ux * projection);
            const double ty = scale * (fy - uy * projection);
            const double tz = scale * (fz - uz * projection);
            AddForce(forces, cap.con, tx, ty, tz);
            AddForce(forces, cap.root, fx - tx, fy - ty, fz - tz);
        }
    }
    return energy;
}
