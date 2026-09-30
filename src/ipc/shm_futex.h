#pragma once
#ifndef MLP_IPC_SHM_FUTEX_H_
#define MLP_IPC_SHM_FUTEX_H_

// futex 等待/唤醒原语与分段超时工具, server / client 两侧共用。

#include <atomic>
#include <chrono>
#include <ctime>

#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "shm_layout.h"

namespace MLPipc {

// futex 原语 (跨进程, 不能用 FUTEX_*_PRIVATE)

// *addr == expect 时睡眠, 最长 timeout_ms (-1 = 无限)
inline auto FutexWait(std::atomic<u32> &addr, u32 expect, long timeout_ms)
    -> int {
    if (timeout_ms < 0) {
        return static_cast<int>(
            syscall(SYS_futex, reinterpret_cast<u32 *>(&addr), FUTEX_WAIT,
                    expect, nullptr, nullptr, 0));
    }
    const struct timespec ts{timeout_ms / 1000, (timeout_ms % 1000) * 1000000L};
    return static_cast<int>(syscall(SYS_futex, reinterpret_cast<u32 *>(&addr),
                                    FUTEX_WAIT, expect, &ts, nullptr, 0));
}

inline auto FutexWake(std::atomic<u32> &addr, int count) -> void {
    syscall(SYS_futex, reinterpret_cast<u32 *>(&addr), FUTEX_WAKE, count,
            nullptr, nullptr, 0);
}

namespace internal {

// 剩余等待时间切片: 分段睡眠, 每段最长 1s, 以便及时发现对端关闭
inline auto NextSlice(const std::chrono::steady_clock::time_point &deadline,
                      bool infinite, bool &expired) -> long {
    if (infinite) { return 1000; }
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
        expired = true;
        return 0;
    }
    const auto left =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
            .count();
    return left < 1000 ? (left < 1 ? 1 : static_cast<long>(left)) : 1000;
}

// 等待循环公共骨架: 查 cond(当前字值) -> 睡 futex -> 重查, 分段超时;
// cond 满足返回 true, 对端关闭或超时返回 false
template <typename F>
inline auto WaitOn(Header *h, std::atomic<u32> &word, long timeout_ms,
                   F &&cond) -> bool {
    const bool infinite = timeout_ms < 0;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(infinite ? 0 : timeout_ms);
    while (true) {
        const u32 cur = word.load(std::memory_order_acquire);
        if (cond(cur)) { return true; }
        if (h->state.load(std::memory_order_acquire) == kStateShutdown) {
            return false;
        }
        bool expired = false;
        const long slice = NextSlice(deadline, infinite, expired);
        if (expired) { return false; }
        FutexWait(word, cur, slice);
    }
}

} // namespace internal

} // namespace MLPipc

#endif // MLP_IPC_SHM_FUTEX_H_
