#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "infer/symmetrix_inferencer.h"
#include "unit.h"

#include "mace_kokkos.hpp"
#include "tools_kokkos.hpp"

namespace {

// Kokkos 运行时：尚未初始化时由本对象初始化，析构时负责 finalize
class KokkosSession {
  public:
    KokkosSession() {
        if (!_kokkos_is_initialized()) {
            _init_kokkos();
            owned = true;
        }
    }
    ~KokkosSession() {
        if (!owned || !_kokkos_is_initialized()) { return; }
        if (_kokkos_live_object_count() != 0) {
            std::cerr
                << "Symmetrix: evaluator still alive during finalization\n";
            return;
        }
        _finalize_kokkos();
    }

    KokkosSession(const KokkosSession &) = delete;
    auto operator=(const KokkosSession &) -> KokkosSession & = delete;

  private:
    bool owned{false};
};

struct SymmetrixChunk {
    std::int64_t atom_begin{0};
    std::int64_t atoms{0};
    std::vector<std::int64_t> ptr;
    std::vector<int> node_types;
};

template <typename Precision>
class SymmetrixInferencerImpl final : public Inferencer {
  public:
    SymmetrixInferencerImpl(const std::string &model_path,
                            const std::string &jit_artifact,
                            const std::string &device,
                            const std::string &execution_profile,
                            const std::string &head, int batch_size)
        : model(model_path, head), batch_size(batch_size) {
        if (device.rfind("cuda", 0) != 0) {
            throw std::runtime_error(
                "SymmetrixInferencer: this build only supports CUDA devices");
        }
        if (batch_size < 1) {
            throw std::runtime_error("SymmetrixInferencer: batch must be >= 1");
        }

        model.set_streamed_edges("direct");
        model.load_jit_device_plugin(jit_artifact);
        if (!model.jit_device_plugin_ready()) {
            throw std::runtime_error(
                "SymmetrixInferencer: CUDA JIT artifact is not ready");
        }

        model.set_execution_plan_request("direct", execution_profile);
        model.resolve_execution_plan();

        r_max = model.r_cut;
        z_map.assign(119, -1);
        for (std::size_t index = 0; index < model.atomic_numbers_host.size();
             ++index) {
            const int z = model.atomic_numbers_host[index];
            if (z < 0 || z >= static_cast<int>(z_map.size())) {
                throw std::runtime_error(
                    "SymmetrixInferencer: atomic number out of range");
            }
            z_map[static_cast<std::size_t>(z)] = static_cast<int>(index);
        }
    }

    auto Prepare(const ModelInput &input) -> void override {
        CheckInput(input);
        chunks.clear();

        const auto count = static_cast<std::int64_t>(input.ptr.size()) - 1;
        for (std::int64_t begin = 0; begin < count; begin += batch_size) {
            const std::int64_t end = std::min(begin + batch_size, count);
            chunks.push_back(BuildChunk(input, begin, end));
        }

        ptr_cache = input.ptr;
        z_cache = input.z;
        prepared = true;
    }

    [[nodiscard]] auto Forward(const ModelInput &input)
        -> ModelOutput override {
        CheckInput(input);
        if (!prepared || input.ptr != ptr_cache || input.z != z_cache) {
            throw std::runtime_error(
                "SymmetrixInferencer: input layout differs from Prepare");
        }

        ModelOutput output;
        output.energy.reserve(ptr_cache.size() - 1);
        output.forces.reserve(input.positions.size());
        for (auto &chunk : chunks) { RunChunk(chunk, input, output); }
        return output;
    }

  private:
    auto CheckInput(const ModelInput &input) const -> void {
        if (input.ptr.empty() || input.ptr.front() != 0) {
            throw std::runtime_error(
                "SymmetrixInferencer: ptr must start at 0");
        }
        if (static_cast<std::int64_t>(input.z.size()) != input.ptr.back()) {
            throw std::runtime_error(
                "SymmetrixInferencer: z length does not match ptr");
        }
        if (static_cast<std::int64_t>(input.positions.size()) !=
            input.ptr.back() * 3) {
            throw std::runtime_error(
                "SymmetrixInferencer: positions length does not match ptr");
        }
        for (std::size_t index = 1; index < input.ptr.size(); ++index) {
            if (input.ptr[index] < input.ptr[index - 1]) {
                throw std::runtime_error(
                    "SymmetrixInferencer: ptr is not monotonic");
            }
        }
    }

    auto BuildChunk(const ModelInput &input, std::int64_t begin,
                    std::int64_t end) const -> SymmetrixChunk {
        SymmetrixChunk chunk;
        chunk.atom_begin = input.ptr[begin];
        chunk.atoms = input.ptr[end] - chunk.atom_begin;

        chunk.ptr.reserve(end - begin + 1);
        for (std::int64_t index = begin; index <= end; ++index) {
            chunk.ptr.push_back(input.ptr[index] - chunk.atom_begin);
        }

        chunk.node_types.reserve(chunk.atoms);
        for (std::int64_t atom = 0; atom < chunk.atoms; ++atom) {
            const int z = input.z[chunk.atom_begin + atom];
            if (z < 0 || z >= static_cast<int>(z_map.size()) || z_map[z] < 0) {
                throw std::runtime_error("SymmetrixInferencer: atomic number " +
                                         std::to_string(z) +
                                         " is not in the model");
            }
            chunk.node_types.push_back(z_map[z]);
        }

        return chunk;
    }

    auto RunChunk(SymmetrixChunk &chunk, const ModelInput &input,
                  ModelOutput &output) -> void {
        std::vector<int> num_neigh(chunk.atoms, 0);
        std::vector<int> neigh_indices;
        std::vector<int> neigh_types;
        std::vector<double> xyz;
        std::vector<double> radii;

        const double cutoff_squared = r_max * r_max;
        const auto structure_count =
            static_cast<std::int64_t>(chunk.ptr.size()) - 1;

        for (std::int64_t structure = 0; structure < structure_count;
             ++structure) {
            const auto begin = chunk.ptr[structure];
            const auto end = chunk.ptr[structure + 1];

            for (std::int64_t i = begin; i < end; ++i) {
                for (std::int64_t j = begin; j < end; ++j) {
                    if (i == j) { continue; }
                    const double dx =
                        (input.positions[3 * (chunk.atom_begin + j)] -
                         input.positions[3 * (chunk.atom_begin + i)]) *
                        unit::NANOMETER2ANGSTROM;
                    const double dy =
                        (input.positions[3 * (chunk.atom_begin + j) + 1] -
                         input.positions[3 * (chunk.atom_begin + i) + 1]) *
                        unit::NANOMETER2ANGSTROM;
                    const double dz =
                        (input.positions[3 * (chunk.atom_begin + j) + 2] -
                         input.positions[3 * (chunk.atom_begin + i) + 2]) *
                        unit::NANOMETER2ANGSTROM;
                    const double distance_squared = dx * dx + dy * dy + dz * dz;
                    if (distance_squared >= cutoff_squared) { continue; }

                    neigh_indices.push_back(static_cast<int>(j));
                    neigh_types.push_back(chunk.node_types[j]);
                    xyz.push_back(dx);
                    xyz.push_back(dy);
                    xyz.push_back(dz);
                    radii.push_back(std::sqrt(distance_squared));
                    ++num_neigh[i];
                }
            }
        }

        model.prepare_active_types(chunk.node_types);
        const auto generation = model.prepare_factorized_graph(
            static_cast<int>(chunk.atoms), chunk.node_types, num_neigh,
            neigh_indices, neigh_types);
        model.compute_prepared_factorized(generation, xyz, radii);
        model.reduce_prepared_node_forces(generation);

        const auto energies = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), model.node_energies);
        const auto atom_forces = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), model.atom_forces);

        for (std::int64_t structure = 0; structure < structure_count;
             ++structure) {
            double energy = 0.0;
            for (std::int64_t atom = chunk.ptr[structure];
                 atom < chunk.ptr[structure + 1]; ++atom) {
                energy += energies(atom);
            }
            output.energy.push_back(energy * unit::EV2KJ);
        }

        for (std::int64_t atom = 0; atom < 3 * chunk.atoms; ++atom) {
            output.forces.push_back(atom_forces(atom) *
                                    unit::EV_ANGSTROM2KJ_NANOMETER);
        }
    }

    // 须在 model 之前构造、之后析构：Kokkos 先初始化，evaluator 释放后才 finalize
    KokkosSession session;
    MACEKokkos<Precision> model;
    int batch_size;
    std::vector<int> z_map;
    std::vector<SymmetrixChunk> chunks;
    std::vector<std::int64_t> ptr_cache;
    std::vector<int> z_cache;
    bool prepared{false};
};

auto IsPrecision(const std::string &precision, const std::string &name)
    -> bool {
    std::string key = precision;
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (name == "fp32") { return key == "fp32" || key == "float32"; }
    return key == "fp64" || key == "float64";
}

} // namespace

auto MakeSymmetrixInferencer(const std::string &model_path,
                             const std::string &jit_artifact,
                             const std::string &device,
                             const std::string &precision,
                             const std::string &execution_profile,
                             const std::string &head, int batch_size)
    -> std::unique_ptr<Inferencer> {
    if (model_path.empty()) {
        throw std::runtime_error("SymmetrixInferencer: model path is empty");
    }
    if (jit_artifact.empty()) {
        throw std::runtime_error("SymmetrixInferencer: JIT artifact is empty");
    }
    if (IsPrecision(precision, "fp32")) {
        return std::make_unique<SymmetrixInferencerImpl<float>>(
            model_path, jit_artifact, device, execution_profile, head,
            batch_size);
    }
    if (IsPrecision(precision, "fp64")) {
        return std::make_unique<SymmetrixInferencerImpl<double>>(
            model_path, jit_artifact, device, execution_profile, head,
            batch_size);
    }
    throw std::runtime_error(
        "SymmetrixInferencer: precision must be fp32 or fp64, got " +
        precision);
}
