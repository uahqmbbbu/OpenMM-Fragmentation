#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <ctime>
#include <fstream>
#include <string>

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

// 进程已退出但尚未被父进程回收（僵尸）时 kill(pid, 0) 仍然成功，需读
// /proc/<pid>/stat 中命令名之后的状态字符；读不到时交给下一次 kill 判断
inline auto ProcessIsZombie(pid_t pid) -> bool {
    std::ifstream stat("/proc/" + std::to_string(pid) + "/stat");
    std::string line;
    if (!std::getline(stat, line)) { return false; }
    const auto paren = line.rfind(')');
    if (paren == std::string::npos || paren + 2 >= line.size()) {
        return false;
    }
    const char state = line[paren + 2];
    return state == 'Z' || state == 'X';
}

// client 已 attach 且其进程已退出（崩溃或被杀，未能报告错误）。shell 脚本
// 常在等待 main 结束后才 wait client，期间退出的 client 是僵尸进程
inline auto ClientGone(const Header &h) -> bool {
    const u32 value = h.client_pid.load(std::memory_order_acquire);
    if (value == 0) { return false; }
    const auto pid = static_cast<pid_t>(value);
    if (kill(pid, 0) != 0 && errno == ESRCH) { return true; }
    return ProcessIsZombie(pid);
}

// server 等待时检查 client 进程的间隔
constexpr long kClientPollMs = 500;

// 等待 word 满足 cond。通道关闭或 client 报告错误时返回 false；check_client
// 时（server 一侧）每隔 kClientPollMs 检查 client 进程，已退出时同样返回 false
template <typename F>
inline auto WaitOn(Header *h, std::atomic<u32> &word, long timeout_ms, F &&cond,
                   bool check_client = false) -> bool {
    const bool infinite = timeout_ms < 0;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(infinite ? 0 : timeout_ms);
    while (true) {
        const u32 cur = word.load(std::memory_order_acquire);
        if (cond(cur)) { return true; }
        const u32 state = h->state.load(std::memory_order_acquire);
        if (state == kStateShutdown || state == kStateClientError) {
            return false;
        }
        if (check_client && ClientGone(*h)) { return false; }

        long slice = check_client ? kClientPollMs : -1;
        if (!infinite) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) { return false; }
            const auto left =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline -
                                                                      now)
                    .count();
            const long remaining = left < 1 ? 1 : static_cast<long>(left);
            slice = slice < 0 ? remaining : std::min(slice, remaining);
        }
        FutexWait(word, cur, slice);
    }
}

} // namespace internal
} // namespace MLPipc
