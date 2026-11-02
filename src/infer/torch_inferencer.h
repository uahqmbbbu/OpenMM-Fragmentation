#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "infer/infer.h"

#include <torch/script.h>

enum class ModelKind : std::uint8_t { MACE, MACE_LES };

auto ParseModelKind(const std::string &name) -> ModelKind;

struct Chunk {
    std::int64_t atom_begin{0};
    std::int64_t atoms{0};
    std::int64_t edge_cap{0};

    torch::Tensor pinned_pos;
    torch::Tensor positions;
    torch::Tensor cell;
    torch::Tensor ptr;
    torch::Tensor batch;
    torch::Tensor node_attrs;
    torch::Tensor sys_mask;
    torch::Tensor eye3;
    torch::Tensor pbc;
    torch::Tensor head;
    torch::Tensor edge_index;
    torch::Tensor shifts;
    torch::Tensor unit_shifts;
};

class TorchInferencer final : public Inferencer {
  public:
    TorchInferencer(ModelKind kind, const std::string &model_path,
                    const std::string &device, const std::string &precision,
                    int batch_size);

    auto Prepare(const ModelInput &input) -> void override;
    [[nodiscard]] auto Forward(const ModelInput &input) -> ModelOutput override;

  private:
    auto CheckInput(const ModelInput &input) const -> void;
    auto BuildChunk(const ModelInput &input, std::int64_t begin,
                    std::int64_t end) -> Chunk;
    auto RunChunk(Chunk &chunk, const ModelInput &input, ModelOutput &output)
        -> void;

    ModelKind kind;
    torch::jit::script::Module model;
    torch::Device device;
    torch::ScalarType dtype;
    int batch_size;

    torch::Tensor r_max_sq;
    std::int64_t num_classes{0};
    std::vector<std::int64_t> z_map;
    torch::Tensor z_map_device;

    std::vector<Chunk> chunks;
    std::vector<std::int64_t> ptr_cache;
    std::vector<int> z_cache;
    bool prepared{false};
};
