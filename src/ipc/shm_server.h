#pragma once
#ifndef MLP_IPC_SHM_SERVER_H_
#define MLP_IPC_SHM_SERVER_H_

// server 侧 (OpenMM kernel 使用): 建通道、每步一次请求-响应往返、关闭。
// server 写 flags / box / positions (posforce 缓冲区) 与 topo,
// 读 energy / forces (同一块 posforce 缓冲区, client 已就地覆盖)。

#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sys/mman.h>

#include "shm_futex.h"
#include "shm_layout.h"
#include "shm_os.h"

namespace MLPipc {

// server 侧通道: 通用句柄基座 + 本侧读写的地址, 建通道时用偏移常量
// 一次性解析成热路径指针; RAII, 析构自动 Destroy
struct ServerChannel : Channel {
    u32 *flags{nullptr};           // 每步写
    double *box{nullptr};          // f64[9], 每步写
    const double *energy{nullptr}; // 每步读
    double *data{nullptr};         // f64[3N]: 写 positions, 读 forces

    ServerChannel() = default;
    ServerChannel(const ServerChannel &) = delete;
    auto operator=(const ServerChannel &) -> ServerChannel & = delete;

    ServerChannel(ServerChannel &&o) noexcept
        : Channel(static_cast<Channel &&>(o)),
          flags(std::exchange(o.flags, nullptr)),
          box(std::exchange(o.box, nullptr)),
          energy(std::exchange(o.energy, nullptr)),
          data(std::exchange(o.data, nullptr)) {}

    auto operator=(ServerChannel &&o) noexcept -> ServerChannel & {
        if (this != &o) {
            Destroy();
            Channel::operator=(static_cast<Channel &&>(o));
            flags = std::exchange(o.flags, nullptr);
            box = std::exchange(o.box, nullptr);
            energy = std::exchange(o.energy, nullptr);
            data = std::exchange(o.data, nullptr);
        }
        return *this;
    }

    ~ServerChannel() { Destroy(); }

    auto InitImage(u32 num_atoms, u64 topo_size) -> void;
    auto ResolveAddresses() -> void;
    auto Publish() -> void;
    auto BroadcastShutdown() -> void;
    auto Destroy() noexcept -> void;
};

// 初始化头部: 逐字段写 (原子量即裸字, operator= 即 store), magic 保持 0
inline auto ServerChannel::InitImage(u32 num_atoms, u64 topo_size) -> void {
    header->magic = 0;
    header->version = kVersion;
    header->state = kStateWaitingClient;
    header->request_seq = 0;
    header->response_seq = 0;
    header->num_atoms = num_atoms;
    header->topo_size = topo_size;
    std::memset(header->reserved, 0, sizeof(header->reserved));
}

// 用偏移常量把本侧读写的地址解析进句柄; 纯计算, 不会失败
inline auto ServerChannel::ResolveAddresses() -> void {
    auto *base = reinterpret_cast<char *>(header);
    flags = reinterpret_cast<u32 *>(base + FlagsOffset);
    box = reinterpret_cast<double *>(base + BoxOffset);
    energy = reinterpret_cast<const double *>(base + EnergyOffset);
    data = reinterpret_cast<double *>(base + PosForceOffset);
}

// 发布通道: 头部与 topo 写完后调用, client 见到 magic 即代表全部完整
inline auto ServerChannel::Publish() -> void {
    std::atomic_thread_fence(std::memory_order_release);
    header->magic = kMagic;
}

// 置关闭标志并唤醒所有可能睡在 futex 字上的等待方
inline auto ServerChannel::BroadcastShutdown() -> void {
    header->state.store(kStateShutdown, std::memory_order_release);
    FutexWake(header->state, INT32_MAX);
    FutexWake(header->request_seq, INT32_MAX);
    FutexWake(header->response_seq, INT32_MAX);
}

// 广播关闭、解映射、unlink 名字; 幂等
inline auto ServerChannel::Destroy() noexcept -> void {
    if (header != nullptr) { BroadcastShutdown(); }
    internal::UnmapHandle(*this);
    if (!name.empty()) { shm_unlink(name.c_str()); }
    flags = nullptr;
    box = nullptr;
    energy = nullptr;
    data = nullptr;
}

// 创建通道; topo_blob 非空时附带拓扑 (建通道时一次性写入)
inline auto ServerCreate(const std::string &name, u32 num_atoms,
                         const void *topo_data, std::size_t topo_size)
    -> ServerChannel {
    if (num_atoms == 0) { throw std::runtime_error("MLP shm: num_atoms is 0"); }
    if (topo_data == nullptr && topo_size != 0) {
        throw std::runtime_error("MLP shm: topo data is null");
    }

    ServerChannel ch;
    ch.name = NormalizeName(name);
    ch.map_size = TotalSize(num_atoms, topo_size); // 先算总量

    const auto fresh = internal::MapFresh(ch.name, ch.map_size); // 再申请
    ch.fd = fresh.first;
    ch.header = static_cast<Header *>(fresh.second);

    ch.InitImage(num_atoms, topo_size); // 写头部
    ch.ResolveAddresses();
    if (topo_size > 0) { // topo 与 posforce 缓冲同起点, 只写这一次
        std::memcpy(reinterpret_cast<char *>(ch.header) + TopoOffset, topo_data,
                    topo_size);
    }
    ch.Publish(); // 静态内容就绪, 最后写 magic
    return ch;
}

inline auto ServerCreate(const std::string &name, u32 num_atoms,
                         const std::vector<char> &topo_blob) -> ServerChannel {
    return ServerCreate(name, num_atoms,
                        topo_blob.empty() ? nullptr : topo_blob.data(),
                        topo_blob.size());
}

// 等 client attach (state: 0 -> 1); 超时或关闭返回 false
inline auto ServerWaitClientReady(Channel &ch, long timeout_ms) -> bool {
    return internal::WaitOn(ch.header, ch.header->state, timeout_ms,
                            [](u32 s) { return s == kStateReady; });
}

// 写一步输入发给 client 并等它写回结果; 超时或对方关闭返回 false。
// 返回 true 后结果在 *ch.energy 与 ch.data (forces) 里。
inline auto ServerStep(ServerChannel &ch, const double *positions,
                       const double *box9, bool want_energy, bool want_forces,
                       long timeout_ms) -> bool {
    Header *h = ch.header;

    u32 flags = 0;
    if (want_energy) { flags |= kFlagEnergy; }
    if (want_forces) { flags |= kFlagForces; }
    *ch.flags = flags;

    if (want_energy || want_forces) {
        std::memcpy(ch.box, box9, sizeof(double) * 9);
        std::memcpy(ch.data, positions, sizeof(double) * 3 * h->num_atoms);
    }

    const u32 seq = h->request_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    FutexWake(h->request_seq, 1);
    return internal::WaitOn(h, h->response_seq, timeout_ms,
                            [seq](u32 cur) { return cur == seq; });
}

} // namespace MLPipc

#endif // MLP_IPC_SHM_SERVER_H_
