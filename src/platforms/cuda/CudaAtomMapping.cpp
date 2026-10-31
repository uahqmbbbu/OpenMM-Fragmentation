#include "CudaAtomMapping.h"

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

    uploadMapping();
    cu->addReorderListener(new CudaAtomMappingReorderListener(*this));
}

auto Modify::CudaAtomMapping::uploadMapping() -> void {
    cu->setAsCurrent();
    const auto &atom_index = cu->getAtomIndex();
    std::vector<int> original_to_device(atom_index.size(), -1);
    for (int device = 0; device < static_cast<int>(atom_index.size());
         ++device) {
        const int original = atom_index[device];
        if (original < 0 || original >= static_cast<int>(atom_index.size())) {
            throw OpenMM::OpenMMException(
                "ModifyForce CUDA: invalid OpenMM atom index mapping");
        }
        original_to_device[original] = device;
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
}
