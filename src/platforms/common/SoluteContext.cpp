#include "SoluteContext.h"

auto Modify::SetSoluteContextPositions(
    OpenMM::ContextImpl &full_context, OpenMM::Context &solute_context,
    const std::vector<OpenMM::Vec3> &positions) -> void {
    if (solute_context.getSystem().usesPeriodicBoundaryConditions()) {
        OpenMM::Vec3 a, b, c;
        full_context.getPeriodicBoxVectors(a, b, c);
        solute_context.setPeriodicBoxVectors(a, b, c);
    }
    solute_context.setPositions(positions);
}
