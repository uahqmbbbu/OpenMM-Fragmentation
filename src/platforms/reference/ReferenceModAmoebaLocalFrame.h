#pragma once

#include <vector>

#include "ReferenceModAmoebaTypes.h"

namespace Modify::amoeba {

// 按轴类型构造局部坐标系，把局部多极矩旋转到实验室坐标系
auto RotateToLabFrame(const MultipoleSite &site, int particle,
                      const std::vector<OpenMM::Vec3> &positions) -> Multipole;

// 把作用在多极矩上的扭矩转换为轴原子与中心原子上的力，累加到 forces
auto MapTorqueToForces(const MultipoleSite &site, int particle,
                       const std::vector<OpenMM::Vec3> &positions,
                       const OpenMM::Vec3 &torque,
                       std::vector<OpenMM::Vec3> &forces) -> void;

} // namespace Modify::amoeba
