#pragma once

#include <atomic>
#include <chrono>
#include <ctime>

#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "shm_channel.h"

namespace MLPipc {

inline auto FutexWait(std::atomic<u32> &addr, u32 expect, long timeout_ms)
    -> int {
    if (timeout_ms < 0) {
        return static_cast<int>(
            syscall(SYS_futex, reinterpret_cast<u32 *>(&addr), FUTEX_WAIT,
                    expect, nullptr, nullptr, 0));
    }
    const struct timespec ts{.tv_sec = timeout_ms / 1000,
                             .tv_nsec = (timeout_ms % 1000) * 1000000L};
    return static_cast<int>(syscall(SYS_futex, reinterpret_cast<u32 *>(&addr),
                                    FUTEX_WAIT, expect, &ts, nullptr, 0));
}

inline auto FutexWake(std::atomic<u32> &addr, int count) -> void {
    syscall(SYS_futex, reinterpret_cast<u32 *>(&addr), FUTEX_WAKE, count,
            nullptr, nullptr, 0);
}

namespace internal {

template <typename F>
inline auto WaitOn(Header *h, std::atomic<u32> &word, long timeout_ms, F &&cond)
    -> bool {
    const bool infinite = timeout_ms < 0;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(infinite ? 0 : timeout_ms);
    while (true) {
        const u32 cur = word.load(std::memory_order_acquire);
        if (cond(cur)) { return true; }
        if (h->state.load(std::memory_order_acquire) == kStateShutdown) {
            return false;
        }

        long slice = -1;
        if (!infinite) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) { return false; }
            const auto left =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline -
                                                                      now)
                    .count();
            slice = left < 1 ? 1 : static_cast<long>(left);
        }
        FutexWait(word, cur, slice);
    }
}

} // namespace internal
} // namespace MLPipc
