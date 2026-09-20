#include "ReferenceMLPKernel.h"
#include "MLPForce.h"

#include <openmm/System.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

#include <iostream>

using namespace MLP;

using OpenMM::ContextImpl;
using OpenMM::Platform;
using OpenMM::ReferencePlatform;
using OpenMM::System;
using OpenMM::Vec3;

ReferenceMLPKernel::ReferenceMLPKernel(std::string name,
                                       const Platform &platform)
    : MLPKernel(name, platform) {}

ReferenceMLPKernel::~ReferenceMLPKernel() {};

auto ReferenceMLPKernel::initialize(const System &system, const MLPForce &force)
    -> void {
    // 准备基础信息

    std::cout << "Initialize MLP Kernel on Reference Platform!" << std::endl;
}

auto ReferenceMLPKernel::execute(ContextImpl &context, bool includeForces,
                                 bool includeEnergy, int groups) -> double {
    const auto &sys = context.getSystem();
    const auto &data = reinterpret_cast<ReferencePlatform::PlatformData *>(
        context.getPlatformData());

    // 1. 获取原子坐标
    const std::vector<Vec3> &pos = *(data->positions);
    const double *pos_ptr = reinterpret_cast<const double *>(pos.data());

    // 2. 获取盒子向量
    auto getBox = [&]() -> std::vector<double> {
        std::vector<double> dbox = {box_size, 0.0, 0.0, 0.0,     box_size,
                                    0.0,      0.0, 0.0, box_size};
        if (sys.usesPeriodicBoundaryConditions()) {
            Vec3 *box = data->periodicBoxVectors;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) { dbox[3 * i + j] = box[i][j]; }
            }
        }
        return dbox;
    };
    std::vector<double> vec_box = getBox();

    // 3. 获取力向量
    std::vector<Vec3> &forces = *(data->forces);

    double *force_ptr = reinterpret_cast<double *>(forces.data());
    double mlp_energy = 0.0;
    // mlp_energy += calculator->Execute(vec_box, pos_ptr, force_ptr,
    //  includeEnergy, includeForces);
    if (includeEnergy == false) mlp_energy = 0.0;

    return mlp_energy;
}
