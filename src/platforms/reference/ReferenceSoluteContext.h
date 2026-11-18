#pragma once

#include <vector>

#include <openmm/Context.h>
#include <openmm/Vec3.h>
#include <openmm/internal/ContextImpl.h>

namespace Modify {

// Reference 平台：从 full Context 取溶质坐标（写入 solute_positions）
// 并设置到溶质 Context，ModMM 与 ModAmoeba 共用
auto UpdateSoluteContext(OpenMM::ContextImpl &full_context,
                         const std::vector<int> &solute_to_full,
                         std::vector<OpenMM::Vec3> &solute_positions,
                         OpenMM::Context &solute_context) -> void;

} // namespace Modify
