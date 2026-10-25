#pragma once
// AMOEBA (TinkerFiles 路径) 体系的力组分配, 与 md.h 的 AssignForceGroups
// 平行, 编号语义一致:
//   1 MLP, 2 成键 (键/角/扭转及拉伸-弯曲等耦合项), 3 非键 (多极/vdW/色散/GB),
//   4 CMMotionRemover.
// 按类型匹配, 不受 TinkerFiles 力命名影响.

#include <openmm/AmoebaGeneralizedKirkwoodForce.h>
#include <openmm/AmoebaMultipoleForce.h>
#include <openmm/AmoebaTorsionTorsionForce.h>
#include <openmm/AmoebaVdwForce.h>
#include <openmm/AmoebaWcaDispersionForce.h>
#include <openmm/CMMotionRemover.h>
#include <openmm/CustomAngleForce.h>
#include <openmm/CustomBondForce.h>
#include <openmm/CustomCompoundBondForce.h>
#include <openmm/Force.h>
#include <openmm/HarmonicAngleForce.h>
#include <openmm/HarmonicBondForce.h>
#include <openmm/PeriodicTorsionForce.h>
#include <openmm/System.h>

namespace md {

inline auto AssignAmoebaForceGroups(OpenMM::System &system, OpenMM::Force &mlp)
    -> void {
    mlp.setForceGroup(1);
    for (int i = 0; i < system.getNumForces(); ++i) {
        OpenMM::Force &force = system.getForce(i);
        if (dynamic_cast<OpenMM::HarmonicBondForce *>(&force) ||
            dynamic_cast<OpenMM::HarmonicAngleForce *>(&force) ||
            dynamic_cast<OpenMM::PeriodicTorsionForce *>(&force) ||
            dynamic_cast<OpenMM::CustomBondForce *>(&force) ||
            dynamic_cast<OpenMM::CustomAngleForce *>(&force) ||
            dynamic_cast<OpenMM::CustomCompoundBondForce *>(&force) ||
            dynamic_cast<OpenMM::AmoebaTorsionTorsionForce *>(&force)) {
            force.setForceGroup(2);
        } else if (dynamic_cast<OpenMM::AmoebaMultipoleForce *>(&force) ||
                   dynamic_cast<OpenMM::AmoebaVdwForce *>(&force) ||
                   dynamic_cast<OpenMM::AmoebaWcaDispersionForce *>(&force) ||
                   dynamic_cast<OpenMM::AmoebaGeneralizedKirkwoodForce *>(
                       &force)) {
            force.setForceGroup(3);
        } else if (dynamic_cast<OpenMM::CMMotionRemover *>(&force)) {
            force.setForceGroup(4);
        }
    }
}

} // namespace md
