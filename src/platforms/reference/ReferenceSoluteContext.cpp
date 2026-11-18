#include "ReferenceSoluteContext.h"
#include "platforms/common/SoluteContext.h"

#include <openmm/reference/ReferencePlatform.h>

auto Modify::UpdateSoluteContext(OpenMM::ContextImpl &full_context,
                                 const std::vector<int> &solute_to_full,
                                 std::vector<OpenMM::Vec3> &solute_positions,
                                 OpenMM::Context &solute_context) -> void {
    const auto &data =
        *reinterpret_cast<OpenMM::ReferencePlatform::PlatformData *>(
            full_context.getPlatformData());
    const auto &full_positions = *data.positions;
    const auto n = static_cast<int>(solute_to_full.size());
    solute_positions.resize(n);
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        solute_positions[i] = full_positions[solute_to_full[i]];
    }
    SetSoluteContextPositions(full_context, solute_context, solute_positions);
}
