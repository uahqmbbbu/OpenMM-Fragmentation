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

// 继承自 OpenMM::Force 的公共接口。
// kernel 把坐标/盒子写进共享内存, 由外部 client 完成全部计算。
// 体系拓扑 (分片/修正所需) 以序列化 blob 形式随通道一次性下发,
// 序列化格式见 entrance/topo_serialize.h。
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
