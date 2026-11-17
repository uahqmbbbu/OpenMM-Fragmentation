#include "CudaAtomMapping.h"

#include <algorithm>
#include <utility>

#include <openmm/OpenMMException.h>

class Modify::CudaAtomMappingReorderListener
    : public OpenMM::ComputeContext::ReorderListener {
  public:
    explicit CudaAtomMappingReorderListener(CudaAtomMapping &mapping)
        : mapping(mapping) {}

    auto execute() -> void override { mapping.uploadMapping(); }

  private:
    CudaAtomMapping &mapping;
};

auto Modify::CudaAtomMapping::initialize(OpenMM::CudaContext &context,
                                         std::vector<int> mapping) -> void {
    cu = &context;
    cu->setAsCurrent();

    solute_to_full = std::move(mapping);
    device_map.initialize<int>(*cu, solute_to_full.size(),
                               "modifySoluteToDevice");
    cell_offsets.assign(3 * solute_to_full.size(), 0);
    device_cell_offsets.initialize<int>(
        *cu, std::max<std::size_t>(cell_offsets.size(), 1),
        "modifySoluteCellOffsets");
    device_cell_offsets.upload(std::vector<int>(device_cell_offsets.getSize()));

    uploadMapping();
    cu->addReorderListener(new CudaAtomMappingReorderListener(*this));
}

auto Modify::CudaAtomMapping::uploadMapping() -> void {
    cu->setAsCurrent();
    const auto &atom_index = cu->getAtomIndex();
    std::vector<int> original_to_device(atom_index.size(), -1);
    for (int device_idx = 0; device_idx < static_cast<int>(atom_index.size());
         ++device_idx) {
        const int original = atom_index[device_idx];
        if (original < 0 || original >= static_cast<int>(atom_index.size())) {
            throw OpenMM::OpenMMException(
                "ModifyForce CUDA: invalid OpenMM atom index mapping");
        }
        original_to_device[original] = device_idx;
    }

    std::vector<int> mapped(solute_to_full.size());
    for (int i = 0; i < static_cast<int>(solute_to_full.size()); ++i) {
        const int original = solute_to_full[i];
        if (original < 0 || original >= static_cast<int>(atom_index.size()) ||
            original_to_device[original] < 0) {
            throw OpenMM::OpenMMException(
                "ModifyForce CUDA: solute-to-full atom index is out of range");
        }
        mapped[i] = original_to_device[original];
    }
    device_map.upload(mapped);
    solute_to_device = std::move(mapped);
}

auto Modify::CudaAtomMapping::updateCellOffsets() -> OpenMM::CudaArray & {
    const auto &offsets = cu->getPosCellOffsets();
    bool changed = false;
    for (std::size_t i = 0; i < solute_to_device.size(); ++i) {
        const auto &offset = offsets[solute_to_device[i]];
        const int values[3] = {offset.x, offset.y, offset.z};
        for (std::size_t k = 0; k < 3; ++k) {
            if (cell_offsets[3 * i + k] != values[k]) {
                cell_offsets[3 * i + k] = values[k];
                changed = true;
            }
        }
    }
    if (changed) {
        cu->setAsCurrent();
        device_cell_offsets.upload(cell_offsets);
    }
    return device_cell_offsets;
}
