#pragma once
#ifndef MLP_IPC_SHM_CLIENT_H_
#define MLP_IPC_SHM_CLIENT_H_

// client 侧: attach 到 server 已建好的通道, 消费 topo, 等请求、写回结果。
// client 读 flags / box / positions (posforce 缓冲区) 与 topo,
// 写 energy / forces (同一块 posforce 缓冲区, 消费完输入后就地覆盖)。

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <stdexcept>
#include <string>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "shm_futex.h"
#include "shm_layout.h"
#include "shm_os.h"

namespace MLPipc {

// client 侧通道: 通用句柄基座 + 本侧读写的地址, attach 时用偏移常量
// 一次性解析成热路径指针; RAII, 析构自动 Detach
struct ClientChannel : Channel {
    const u32 *flags{nullptr};  // 每步读
    const double *box{nullptr}; // f64[9], 每步读
    double *energy{nullptr};    // 每步写
    double *data{nullptr};      // f64[3N]: 读 positions, 消费后就地写 forces
    const void *topo{nullptr};  // 只在 MarkReady 前有效, 之后该区域被覆盖

    u32 last_request{0}; // 最近一次取走的请求序号

    ClientChannel() = default;
    ClientChannel(const ClientChannel &) = delete;
    auto operator=(const ClientChannel &) -> ClientChannel & = delete;

    ClientChannel(ClientChannel &&o) noexcept
        : Channel(static_cast<Channel &&>(o)),
          flags(std::exchange(o.flags, nullptr)),
          box(std::exchange(o.box, nullptr)),
          energy(std::exchange(o.energy, nullptr)),
          data(std::exchange(o.data, nullptr)),
          topo(std::exchange(o.topo, nullptr)), last_request(o.last_request) {}

    auto operator=(ClientChannel &&o) noexcept -> ClientChannel & {
        if (this != &o) {
            Detach();
            Channel::operator=(static_cast<Channel &&>(o));
            flags = std::exchange(o.flags, nullptr);
            box = std::exchange(o.box, nullptr);
            energy = std::exchange(o.energy, nullptr);
            data = std::exchange(o.data, nullptr);
            topo = std::exchange(o.topo, nullptr);
            last_request = o.last_request;
        }
        return *this;
    }

    ~ClientChannel() { Detach(); }

    auto ResolveAddresses() -> void;
    auto MarkReady() -> void;
    auto Detach() noexcept -> void;
};

// 用偏移常量把本侧读写的地址解析进句柄; 纯计算, 不会失败
inline auto ClientChannel::ResolveAddresses() -> void {
    auto *base = reinterpret_cast<char *>(header);
    flags = reinterpret_cast<const u32 *>(base + FlagsOffset);
    box = reinterpret_cast<const double *>(base + BoxOffset);
    energy = reinterpret_cast<double *>(base + EnergyOffset);
    data = reinterpret_cast<double *>(base + PosForceOffset);
    topo = header->topo_size > 0 ? base + TopoOffset : nullptr;
}

// 标记就绪并唤醒可能在等 client 的 server; 调用前必须已消费 topo
// (随后 server 会覆盖该区域)。server 已关闭则 detach 并抛异常
inline auto ClientChannel::MarkReady() -> void {
    u32 expected = kStateWaitingClient;
    if (header->state.compare_exchange_strong(expected, kStateReady,
                                              std::memory_order_acq_rel)) {
        FutexWake(header->state, INT32_MAX);
    }
    if (header->state.load(std::memory_order_acquire) == kStateShutdown) {
        Detach();
        throw std::runtime_error("MLP shm: server already shutdown");
    }
}

// 解映射并关闭 fd; 幂等
inline auto ClientChannel::Detach() noexcept -> void {
    internal::UnmapHandle(*this);
    flags = nullptr;
    box = nullptr;
    energy = nullptr;
    data = nullptr;
    topo = nullptr;
}

// 轮询等待 server 建通道并 attach; 超时抛 std::runtime_error。
// 返回后先消费 topo (反序列化拷贝走), 再调 MarkReady
inline auto ClientAttach(const std::string &name, int retries = 600,
                         long sleep_ms = 100) -> ClientChannel {
    ClientChannel ch;
    ch.name = NormalizeName(name);
    const struct timespec ts{sleep_ms / 1000, (sleep_ms % 1000) * 1000000L};

    for (int i = 0; i < retries; ++i) {
        do {
            const int new_fd = shm_open(ch.name.c_str(), O_RDWR, 0600);
            if (new_fd < 0) { break; }

            // st_size 即全量 (server 一次 ftruncate 到位), 直接整体映射
            struct stat st;
            if (fstat(new_fd, &st) != 0 ||
                static_cast<std::size_t>(st.st_size) < kHeaderSize) {
                close(new_fd);
                break;
            }
            const auto size = static_cast<std::size_t>(st.st_size);
            void *p = internal::MapRegion(new_fd, size);
            if (p == nullptr) {
                close(new_fd);
                break;
            }

            ch.fd = new_fd;
            ch.map_size = size;
            ch.header = static_cast<Header *>(p);

            if (ch.header->magic != kMagic || ch.header->version != kVersion ||
                ch.header->num_atoms == 0 ||
                size < TotalSize(ch.header->num_atoms, ch.header->topo_size)) {
                ch.Detach();
                break;
            }
            ch.ResolveAddresses();
            return ch;
        } while (false);
        nanosleep(&ts, nullptr);
    }
    throw std::runtime_error("MLP shm: attach timeout: " + ch.name);
}

// 等一个新请求到来 (取走的序号记在 ch.last_request);
// 对方关闭或超时返回 false
inline auto ClientWaitRequest(ClientChannel &ch, long timeout_ms = -1) -> bool {
    return internal::WaitOn(ch.header, ch.header->request_seq, timeout_ms,
                            [&ch](u32 cur) {
                                if (cur == ch.last_request) { return false; }
                                ch.last_request = cur;
                                return true;
                            });
}

// 与 ServerStep 对应的整步: 等新请求 -> compute(ch) 消费 *ch.flags /
// ch.box / ch.data 并写回 *ch.energy 与 ch.data -> 追平序号唤醒 server;
// 对方关闭或超时返回 false
template <typename F>
inline auto ClientStep(ClientChannel &ch, F &&compute, long timeout_ms = -1)
    -> bool {
    if (!ClientWaitRequest(ch, timeout_ms)) { return false; }
    std::forward<F>(compute)(ch);
    ch.header->response_seq.store(ch.last_request, std::memory_order_release);
    FutexWake(ch.header->response_seq, 1);
    return true;
}

} // namespace MLPipc

#endif // MLP_IPC_SHM_CLIENT_H_
