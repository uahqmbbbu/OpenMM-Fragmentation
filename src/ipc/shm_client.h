#pragma once
#ifndef MLP_IPC_SHM_CLIENT_H_
#define MLP_IPC_SHM_CLIENT_H_

// client 侧: attach 到 server 已建好的通道, 等请求、写回结果。

#include <atomic>
#include <cstdint>
#include <ctime>
#include <stdexcept>
#include <string>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "shm_futex.h"
#include "shm_layout.h"
#include "shm_os.h"

namespace MLPipc {

inline auto ClientDetach(Channel &ch) -> void { internal::UnmapHandle(ch); }

namespace internal {

// 从共享内存读目录到句柄缓存, 并逐项做边界校验; 失败返回 false
inline auto LoadDirectory(Channel &ch) -> bool {
    const Header *h = ch.header;
    if (h->num_blocks == 0 || h->num_blocks > kMaxBlocks) { return false; }
    if (ch.map_size < kHeaderSize + h->num_blocks * sizeof(DirEntry)) {
        return false;
    }

    const auto *dir = reinterpret_cast<const DirEntry *>(
        reinterpret_cast<const char *>(h) + kHeaderSize);
    for (u32 i = 0; i < h->num_blocks; ++i) {
        const DirEntry &e = dir[i];
        if (e.unit_size == 0 || e.offset > ch.map_size ||
            e.count > (ch.map_size - e.offset) / e.unit_size) {
            return false;
        }
        ch.blocks[i] = e;
    }
    ch.num_blocks = h->num_blocks;
    return true;
}

// 映射头部, 校验 magic/version 与目录规模, 返回全量映射字节数; 失败返回 0
inline auto GetTotalSize(int fd) -> std::size_t {
    struct stat st;
    if (fstat(fd, &st) != 0 ||
        static_cast<std::size_t>(st.st_size) < kHeaderSize) {
        return 0;
    }

    void *hp = MapRegion(fd, kHeaderSize);
    if (hp == nullptr) { return 0; }
    const auto *head = static_cast<const Header *>(hp);

    const auto total = static_cast<std::size_t>(head->map_size);
    const bool ok = head->magic == kMagic && head->version == kVersion &&
                    head->num_atoms > 0 && head->num_blocks > 0 &&
                    head->num_blocks <= kMaxBlocks && total >= kHeaderSize &&
                    static_cast<std::size_t>(st.st_size) >= total;

    munmap(hp, kHeaderSize);

    return ok ? total : 0;
}

// 尝试打开并映射通道一次; 成功返回 true
inline auto TryAttach(Channel &ch) -> bool {
    const int fd = shm_open(ch.name.c_str(), O_RDWR, 0600);
    if (fd < 0) { return false; }

    const std::size_t total = GetTotalSize(fd);
    void *p = total > 0 ? MapRegion(fd, total) : nullptr;
    if (p == nullptr) {
        close(fd);
        return false;
    }

    ch.fd = fd;
    ch.map_size = total;
    ch.header = static_cast<Header *>(p);
    if (!LoadDirectory(ch) || !ResolveBlocks(ch)) {
        UnmapHandle(ch);
        return false;
    }
    return true;
}

// 标记就绪并唤醒可能在等 client 的 server; server 已关闭则 detach 并抛异常
inline auto MarkReady(Channel &ch) -> void {
    u32 expected = kStateWaitingClient;
    if (ch.header->state.compare_exchange_strong(expected, kStateReady,
                                                 std::memory_order_acq_rel)) {
        FutexWake(ch.header->state, INT32_MAX);
    }
    if (ch.header->state.load(std::memory_order_acquire) == kStateShutdown) {
        UnmapHandle(ch);
        throw std::runtime_error("MLP shm: server already shutdown");
    }
}

} // namespace internal

// 轮询等待 server 建通道并 attach; 超时抛 std::runtime_error
inline auto ClientAttach(const std::string &name, int retries = 600,
                         long sleep_ms = 100) -> Channel {
    Channel ch;
    ch.name = NormalizeName(name);
    const struct timespec ts{sleep_ms / 1000, (sleep_ms % 1000) * 1000000L};

    for (int i = 0; i < retries; ++i) {
        if (internal::TryAttach(ch)) {
            internal::MarkReady(ch);
            return ch;
        }
        nanosleep(&ts, nullptr);
    }
    throw std::runtime_error("MLP shm: attach timeout: " + ch.name);
}

// 等一个新请求到来 (取走的序号记在 ch.last_request);
// 对方关闭或超时返回 false
inline auto ClientWaitRequest(Channel &ch, long timeout_ms = -1) -> bool {
    return internal::WaitOn(ch.header, ch.header->request_seq, timeout_ms,
                            [&ch](u32 cur) {
                                if (cur == ch.last_request) { return false; }
                                ch.last_request = cur;
                                return true;
                            });
}

// 结果写进 header->energy 与 forces 块之后调用: 追平序号并唤醒 server
inline auto ClientRespond(Channel &ch) -> void {
    ch.header->response_seq.store(ch.last_request, std::memory_order_release);
    FutexWake(ch.header->response_seq, 1);
}

} // namespace MLPipc

#endif // MLP_IPC_SHM_CLIENT_H_
