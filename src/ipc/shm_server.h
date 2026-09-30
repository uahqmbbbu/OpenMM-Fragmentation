#pragma once
#ifndef MLP_IPC_SHM_SERVER_H_
#define MLP_IPC_SHM_SERVER_H_

// server 侧 (OpenMM kernel 使用): 建通道、每步一次请求-响应往返、关闭。

#include <atomic>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/mman.h>

#include "shm_futex.h"
#include "shm_layout.h"
#include "shm_os.h"

namespace MLPipc {

namespace internal {

// 在映射起点初始化协议内容: 头部值初始化为 0 后填非零字段, 随后写目录;
// magic 保持 0, 由 Publish 最后写
inline auto InitImage(Channel &ch, u32 num_atoms) -> void {
    auto *h = new (ch.header) Header{};
    h->version = kVersion;
    h->num_atoms = num_atoms;
    h->num_blocks = ch.num_blocks;
    h->map_size = ch.map_size;
    auto *dir =
        reinterpret_cast<DirEntry *>(reinterpret_cast<char *>(h) + kHeaderSize);
    for (u32 i = 0; i < ch.num_blocks; ++i) { dir[i] = ch.blocks[i]; }
}

// 发布通道: 目录与静态块写完后调用, client 见到 magic 即代表全部完整
inline auto Publish(Header *h) -> void {
    std::atomic_thread_fence(std::memory_order_release);
    h->magic = kMagic;
}

// 置关闭标志并唤醒所有可能睡在 futex 字上的等待方
inline auto BroadcastShutdown(Header *h) -> void {
    h->state.store(kStateShutdown, std::memory_order_release);
    FutexWake(h->state, INT32_MAX);
    FutexWake(h->request_seq, INT32_MAX);
    FutexWake(h->response_seq, INT32_MAX);
}

} // namespace internal

// 创建通道; topo_blob 非空时附带一个 TOPO 块 (建通道时一次性写入)
inline auto ServerCreate(const std::string &name, u32 num_atoms,
                         const void *topo_data, std::size_t topo_size)
    -> Channel {
    if (num_atoms == 0) { throw std::runtime_error("MLP shm: num_atoms is 0"); }
    if (topo_data == nullptr && topo_size != 0) {
        throw std::runtime_error("MLP shm: topo data is null");
    }

    Channel ch;
    ch.name = NormalizeName(name);
    ch.map_size =
        internal::PlanLayoutSize(ch, num_atoms, topo_size); // 先算总量

    const auto fresh = internal::MapFresh(ch.name, ch.map_size); // 再申请
    ch.fd = fresh.first;
    ch.header = static_cast<Header *>(fresh.second);

    internal::InitImage(ch, num_atoms); // 写头部与目录
    if (!internal::ResolveBlocks(ch)) { // server 自己摆的目录, 失败即程序错误
        internal::UnmapHandle(ch);
        shm_unlink(ch.name.c_str());
        throw std::runtime_error("MLP shm: resolve blocks failed");
    }
    if (topo_size > 0) { std::memcpy(ch.topo, topo_data, topo_size); }
    internal::Publish(ch.header); // 静态内容就绪, 最后写 magic
    return ch;
}

inline auto ServerCreate(const std::string &name, u32 num_atoms,
                         const std::vector<char> &topo_blob) -> Channel {
    return ServerCreate(name, num_atoms,
                        topo_blob.empty() ? nullptr : topo_blob.data(),
                        topo_blob.size());
}

inline auto ServerDestroy(Channel &ch) -> void {
    if (ch.header != nullptr) { internal::BroadcastShutdown(ch.header); }
    internal::UnmapHandle(ch);
    if (!ch.name.empty()) { shm_unlink(ch.name.c_str()); }
}

// 等 client attach (state: 0 -> 1); 超时或关闭返回 false
inline auto ServerWaitClientReady(Channel &ch, long timeout_ms) -> bool {
    return internal::WaitOn(ch.header, ch.header->state, timeout_ms,
                            [](u32 s) { return s == kStateReady; });
}

// 写一步输入发给 client 并等它写回结果; 超时或对方关闭返回 false。
// 返回 true 后结果在 ch.header->energy 与 ch.forces 里。
inline auto ServerStep(Channel &ch, const double *positions, const double *box9,
                       bool want_energy, bool want_forces, long timeout_ms)
    -> bool {
    Header *h = ch.header;

    u32 flags = 0;
    if (want_energy) { flags |= kFlagEnergy; }
    if (want_forces) { flags |= kFlagForces; }
    h->flags = flags;

    if (want_energy || want_forces) {
        std::memcpy(h->box, box9, sizeof(double) * 9);
        std::memcpy(ch.positions, positions, sizeof(double) * 3 * h->num_atoms);
    }

    const u32 seq = h->request_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    FutexWake(h->request_seq, 1);
    return internal::WaitOn(h, h->response_seq, timeout_ms,
                            [seq](u32 cur) { return cur == seq; });
}

} // namespace MLPipc

#endif // MLP_IPC_SHM_SERVER_H_
