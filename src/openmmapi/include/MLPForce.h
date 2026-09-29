#ifndef MLP_FORCE_H_
#define MLP_FORCE_H_

#include <string>
#include <utility>
#include <vector>

#include "windowsExportMLP.h"

#include <openmm/Force.h>

namespace MLP {
// 提前声明 ForceImpl的子类，用于 createImpl() 的协变返回类型
class MLPImpl;

class OPENMM_EXPORT_MLP MLPForce : public OpenMM::Force {
  public:
    explicit MLPForce(std::string shm_name = "mlp0") : shm_name(shm_name) {}

    ~MLPForce() override = default;

    // 协变返回类型：返回指向其实例化实现的指针
    // 这里的返回类型必须是 ForceImpl 的子类，例如 MLPImpl*
    [[nodiscard]] auto createImpl() const -> OpenMM::ForceImpl * override;
    [[nodiscard]] auto usesPeriodicBoundaryConditions() const -> bool override {
        return false;
    }

    [[nodiscard]] auto getShmName() const -> const std::string & {
        return shm_name;
    }

    auto setTopoBlob(std::vector<char> blob) -> void {
        topo_blob = std::move(blob);
    }
    [[nodiscard]] auto getTopoBlob() const -> const std::vector<char> & {
        return topo_blob;
    }

  private:
    std::string shm_name;
    std::vector<char> topo_blob;
};
} // namespace MLP

#endif // MLP_FORCE_H_
