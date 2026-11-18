#pragma once

#include <vector>

#include <openmm/Context.h>
#include <openmm/Vec3.h>
#include <openmm/internal/ContextImpl.h>

namespace Modify {

// ModMM 与 ModAmoeba 共用：把从 full Context 取出的溶质坐标设置到溶质
// Context。只有溶质 System 周期时才同步 full Context 的盒子。
// 溶质 Context 可以在其他平台或另一张卡上；调用后 CUDA 的当前 Context
// 可能已切换，调用方需重新 setAsCurrent
auto SetSoluteContextPositions(OpenMM::ContextImpl &full_context,
                               OpenMM::Context &solute_context,
                               const std::vector<OpenMM::Vec3> &positions)
    -> void;

} // namespace Modify
