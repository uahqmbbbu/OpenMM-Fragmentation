#ifndef MLP_FORCE_H_
#define MLP_FORCE_H_

#include "internal/windowsExportMLP.h"

#include <openmm/Force.h>

namespace MLP {
// 提前声明 ForceImpl的子类，用于 createImpl() 的协变返回类型
class MLPImpl;

// 继承自 OpenMM::Force 的公共接口，存储所有用户可设置的参数
class OPENMM_EXPORT_MLP MLPForce : public OpenMM::Force {
  public:
    MLPForce() {};
    // MLPForce(const toolkit::INI_V2 &ini_outside) : ini_v2(ini_outside) {}

    virtual ~MLPForce();

    // 协变返回类型：返回指向其实例化实现的指针
    // 这里的返回类型必须是 ForceImpl 的子类，例如 MLPImpl*
    auto createImpl() const -> OpenMM::ForceImpl * override;
    auto usesPeriodicBoundaryConditions() const -> bool override {
        return false;
    }

    // auto setINIv2(const toolkit::INI_V2 &ini_outside) -> void {
    //     ini_v2 = ini_outside;
    // }
    // auto getINIv2() const -> const toolkit::INI_V2 & { return ini_v2; }

    // auto setCalculator(Calculator *calc) -> void { calculator = calc; }
    // auto getCalculator() const -> Calculator * { return calculator; }

  private:
    // toolkit::INI_V2 ini_v2;
    // Calculator *calculator;
};
} // namespace MLP

#endif // MLP_FORCE_H_
