#pragma once
#ifndef MLP_IPC_SHM_CHANNEL_H_
#define MLP_IPC_SHM_CHANNEL_H_

// MLPForce (OpenMM 侧, server) 与外部 client 之间的共享内存通道协议。
// ====================================================================
// v2: 固定头部 + 块目录。同步字段 (futex 字) 必须在固定偏移, 其余内容
// 全部描述为目录项 { tag, unit_size, count, offset } 指向的数据块,
// 新增传输内容 = 新增一个 tag, 不改变协议结构。目录与静态块 (TOPO) 在
// server 写 magic 之前写完, client 见到 magic 即代表二者完整。
//
// 数据零拷贝; 同步用 header 里的两个 futex 序号 (request_seq /
// response_seq) 做严格乒乓: server 每步写好坐标后 request_seq +1 并
// 唤醒; client 写回结果后把 response_seq 追平并唤醒。等待方不占 CPU
// (futex 睡眠)。双方 attach/创建时各解析一次目录并缓存裸指针,
// 热路径上不做任何查找。
//
// 序号溢出安全: futex 只能操作 32 位字, 序号必须是 uint32;
// 判断只比相等、不比大小, 双方在同一点一起回绕 (2^32-1 -> 0) 后依然
// 相等, 因此回绕无害。2^32 步按毫秒级推理连跑也要约 49 天才溢出。
//
// 单位 (OpenMM 原生): 坐标 nm, 盒子 nm, 能量 kJ/mol, 力 kJ/mol/nm。
//
// 内存布局:
//   offset 0        u32 magic        = 0x4D4C5031 ("MLP1")
//   offset 4        u32 version      = 2
//   offset 8        u32 num_atoms    = N
//   offset 12       u32 flags        bit0 = 要能量, bit1 = 要力
//   offset 16       u32 state        0 = 等 client attach
//                                    1 = 就绪
//                                    2 = server 已关闭
//   offset 20       u32 request_seq  futex 字, server 每步 +1
//   offset 24       u32 response_seq futex 字, client 每回追平 request_seq
//   offset 28       u32 num_blocks   目录项数 (<= kMaxBlocks)
//   offset 32       double box[9]    行优先 3x3; 非周期体系全 0
//   offset 104      double energy    client 写回
//   offset 112      u64 map_size     全量映射字节数
//   offset 120      u64 padding      凑齐 128B
//   offset 128      DirEntry directory[num_blocks]
//                   { u32 tag, u32 unit_size, u64 count, u64 offset }
//   之后            数据块, 各自 64B 对齐:
//                   [kTopo]      u8 x topo_len   序列化拓扑 (见 topo_serialize.h),
//                                                一次性, server 建通道时写
//                   [kPositions] f64 x 3N        server 每步写
//                   [kForces]    f64 x 3N        client 每步写 (全体系力增量)
// state / request_seq / response_seq 均为 32 位原子量。
//
// Python 端: mmap 打开 /dev/shm/<name>, 读 128B 头部校验 magic/version,
// 按 num_blocks 解析目录得到各块偏移; futex 可用 ctypes 调
// libc.syscall(SYS_futex=202, FUTEX_WAIT=0, FUTEX_WAKE=1)。

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace MLPipc {

using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 kMagic = 0x4D4C5031; // "MLP1"
constexpr u32 kVersion = 2;
constexpr std::size_t kHeaderSize = 128;
constexpr u32 kMaxBlocks = 16;
constexpr u64 kBlockAlign = 64;

constexpr u32 kFlagEnergy = 1u << 0;
constexpr u32 kFlagForces = 1u << 1;

constexpr u32 kStateWaitingClient = 0;
constexpr u32 kStateReady = 1;
constexpr u32 kStateShutdown = 2;

// 数据块标签; 新增传输内容在这里加一个值
enum class BlockTag : u32 {
    kTopo = 1,      // 序列化 Topology (topo_serialize.h), 一次性
    kPositions = 2, // f64 x 3N, server 每步写
    kForces = 3,    // f64 x 3N, client 每步写 (全体系力增量)
};

struct Header {
    u32 magic;
    u32 version;
    u32 num_atoms;
    u32 flags;
    std::atomic<u32> state;
    std::atomic<u32> request_seq;
    std::atomic<u32> response_seq;
    u32 num_blocks;
    double box[9];
    double energy;
    u64 map_size;
    u64 padding; // 120 -> 128, 目录按 128 对齐
};
static_assert(sizeof(Header) == kHeaderSize, "protocol header must be 128B");

// 目录项: 描述一个数据块的元素大小, 个数与绝对偏移 (shm 内无指针)
struct DirEntry {
    u32 tag;
    u32 unit_size;
    u64 count;
    u64 offset;
};
static_assert(sizeof(DirEntry) == 24, "directory entry must be 24B");

constexpr auto AlignUp(u64 v, u64 align) -> u64 {
    return (v + align - 1) / align * align;
}

// shm_open 要求名字以 '/' 开头且不含其他 '/'
inline auto NormalizeName(const std::string &name) -> std::string {
    if (name.empty()) {
        throw std::runtime_error("MLP shm: channel name is empty");
    }
    return name.front() == '/' ? name : "/" + name;
}

// --------------------------------------------------------------------
// futex 原语 (跨进程, 不能用 FUTEX_*_PRIVATE)
// --------------------------------------------------------------------

// *addr == expect 时睡眠, 最长 timeout_ms (-1 = 无限)。
// 返回 0 表示正常醒来; -1 且 errno == ETIMEDOUT/EAGAIN 分别表示超时/值已变。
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

// --------------------------------------------------------------------
// 通道句柄 (server / client 共用)
// 目录在创建/attach 时解析一次缓存在句柄里 (shm 内目录此后不再变),
// 热路径直接用缓存的偏移。
// --------------------------------------------------------------------

struct Channel {
    int fd{-1};
    std::size_t map_size{0};
    Header *header{nullptr};
    std::string name; // 规范化后的名字, 以 '/' 开头

    std::array<DirEntry, kMaxBlocks> blocks{};
    u32 num_blocks{0};

    [[nodiscard]] auto NumAtoms() const -> u32 { return header->num_atoms; }

    [[nodiscard]] auto FindBlock(u32 tag) const -> const DirEntry * {
        for (u32 i = 0; i < num_blocks; ++i) {
            if (blocks[i].tag == tag) { return &blocks[i]; }
        }
        return nullptr;
    }

    // 块基址 = 映射起点 + offset; 不做校验, 校验在 attach 时完成
    auto BlockPtr(const DirEntry &entry) -> char * {
        return reinterpret_cast<char *>(header) + entry.offset;
    }
    [[nodiscard]] auto BlockPtr(const DirEntry &entry) const -> const char * {
        return reinterpret_cast<const char *>(header) + entry.offset;
    }
};

// 带类型校验的块访问; 块缺失或元素大小不符返回 nullptr
template <typename T>
inline auto BlockData(Channel &ch, BlockTag tag) -> T * {
    const DirEntry *entry = ch.FindBlock(static_cast<u32>(tag));
    if (entry == nullptr || entry->unit_size != sizeof(T)) { return nullptr; }
    return reinterpret_cast<T *>(ch.BlockPtr(*entry));
}

template <typename T>
inline auto BlockData(const Channel &ch, BlockTag tag) -> const T * {
    const DirEntry *entry = ch.FindBlock(static_cast<u32>(tag));
    if (entry == nullptr || entry->unit_size != sizeof(T)) { return nullptr; }
    return reinterpret_cast<const T *>(ch.BlockPtr(*entry));
}

inline auto Positions(Channel &ch) -> double * {
    return BlockData<double>(ch, BlockTag::kPositions);
}
[[nodiscard]] inline auto Positions(const Channel &ch) -> const double * {
    return BlockData<double>(ch, BlockTag::kPositions);
}
inline auto Forces(Channel &ch) -> double * {
    return BlockData<double>(ch, BlockTag::kForces);
}
[[nodiscard]] inline auto Forces(const Channel &ch) -> const double * {
    return BlockData<double>(ch, BlockTag::kForces);
}

// TOPO 块: { 数据指针, 字节数 }; 无 TOPO 块返回 { nullptr, 0 }
[[nodiscard]] inline auto TopoBlob(const Channel &ch)
    -> std::pair<const void *, std::size_t> {
    const DirEntry *entry = ch.FindBlock(static_cast<u32>(BlockTag::kTopo));
    if (entry == nullptr || entry->unit_size != 1) { return {nullptr, 0}; }
    return {ch.BlockPtr(*entry), static_cast<std::size_t>(entry->count)};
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

// client 必需的块: positions / forces, 元素 f64 且长度 3N
inline auto ValidateStepBlocks(const Channel &ch) -> bool {
    const u64 n3 = 3 * static_cast<u64>(ch.NumAtoms());
    for (const u32 tag :
         {static_cast<u32>(BlockTag::kPositions),
          static_cast<u32>(BlockTag::kForces)}) {
        const DirEntry *e = ch.FindBlock(tag);
        if (e == nullptr || e->unit_size != sizeof(double) || e->count != n3) {
            return false;
        }
    }
    return true;
}

} // namespace internal

// --------------------------------------------------------------------
// server 侧 (OpenMM kernel 使用)
// --------------------------------------------------------------------

// 创建通道; topo_blob 非空时附带一个 TOPO 块 (建通道时一次性写入)
inline auto ServerCreate(const std::string &name, u32 num_atoms,
                         const void *topo_data, std::size_t topo_size)
    -> Channel {
    if (num_atoms == 0) { throw std::runtime_error("MLP shm: num_atoms is 0"); }
    if (topo_data == nullptr && topo_size != 0) {
        throw std::runtime_error("MLP shm: topo data is null");
    }

    const u32 num_blocks = topo_size > 0 ? 3 : 2;
    const u64 n3 = 3 * static_cast<u64>(num_atoms);

    // 摆块: TOPO -> POSITIONS -> FORCES, 各自 64B 对齐
    Channel ch;
    u64 offset = AlignUp(kHeaderSize + num_blocks * sizeof(DirEntry),
                         kBlockAlign);
    if (topo_size > 0) {
        ch.blocks[ch.num_blocks++] = {static_cast<u32>(BlockTag::kTopo), 1,
                                      topo_size, offset};
        offset = AlignUp(offset + topo_size, kBlockAlign);
    }
    ch.blocks[ch.num_blocks++] = {static_cast<u32>(BlockTag::kPositions),
                                  sizeof(double), n3, offset};
    offset = AlignUp(offset + n3 * sizeof(double), kBlockAlign);
    ch.blocks[ch.num_blocks++] = {static_cast<u32>(BlockTag::kForces),
                                  sizeof(double), n3, offset};
    offset += n3 * sizeof(double);

    ch.name = NormalizeName(name);
    ch.map_size = static_cast<std::size_t>(offset);

    shm_unlink(ch.name.c_str()); // 清掉上次崩溃的残留
    ch.fd = shm_open(ch.name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    if (ch.fd < 0) {
        throw std::runtime_error("MLP shm: shm_open " + ch.name +
                                 " failed: " + std::strerror(errno));
    }
    if (ftruncate(ch.fd, static_cast<off_t>(ch.map_size)) != 0) {
        const std::string err = std::strerror(errno);
        close(ch.fd);
        shm_unlink(ch.name.c_str());
        throw std::runtime_error("MLP shm: ftruncate failed: " + err);
    }
    void *p = mmap(nullptr, ch.map_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                   ch.fd, 0);
    if (p == MAP_FAILED) {
        const std::string err = std::strerror(errno);
        close(ch.fd);
        shm_unlink(ch.name.c_str());
        throw std::runtime_error("MLP shm: mmap failed: " + err);
    }

    ch.header = new (p) Header{}; // placement new, 值初始化为 0
    ch.header->version = kVersion;
    ch.header->num_atoms = num_atoms;
    ch.header->flags = 0;
    ch.header->state.store(kStateWaitingClient, std::memory_order_relaxed);
    ch.header->request_seq.store(0, std::memory_order_relaxed);
    ch.header->response_seq.store(0, std::memory_order_relaxed);
    ch.header->num_blocks = ch.num_blocks;
    std::memset(ch.header->box, 0, sizeof(ch.header->box));
    ch.header->energy = 0.0;
    ch.header->map_size = ch.map_size;

    // 目录与静态块
    auto *dir = reinterpret_cast<DirEntry *>(reinterpret_cast<char *>(p) +
                                             kHeaderSize);
    for (u32 i = 0; i < ch.num_blocks; ++i) { dir[i] = ch.blocks[i]; }
    if (topo_size > 0) {
        const DirEntry *topo_entry =
            ch.FindBlock(static_cast<u32>(BlockTag::kTopo));
        std::memcpy(ch.BlockPtr(*topo_entry), topo_data, topo_size);
    }

    // magic 最后写: client 见到 magic 即代表头部/目录/静态块完整
    std::atomic_thread_fence(std::memory_order_release);
    ch.header->magic = kMagic;
    return ch;
}

inline auto ServerCreate(const std::string &name, u32 num_atoms,
                         const std::vector<char> &topo_blob) -> Channel {
    return ServerCreate(name, num_atoms,
                        topo_blob.empty() ? nullptr : topo_blob.data(),
                        topo_blob.size());
}

inline auto ServerDestroy(Channel &ch) -> void {
    if (ch.header != nullptr) {
        ch.header->state.store(kStateShutdown, std::memory_order_release);
        FutexWake(ch.header->state, INT32_MAX);
        FutexWake(ch.header->request_seq, INT32_MAX);
        FutexWake(ch.header->response_seq, INT32_MAX);
        munmap(ch.header, ch.map_size);
        ch.header = nullptr;
    }
    if (ch.fd >= 0) {
        close(ch.fd);
        ch.fd = -1;
    }
    if (!ch.name.empty()) { shm_unlink(ch.name.c_str()); }
}

// 等 client attach (state: 0 -> 1); 超时返回 false
inline auto ServerWaitClientReady(Channel &ch, long timeout_ms) -> bool {
    Header *h = ch.header;
    const bool infinite = timeout_ms < 0;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(infinite ? 0 : timeout_ms);
    while (true) {
        const u32 s = h->state.load(std::memory_order_acquire);
        if (s == kStateReady) { return true; }
        if (s == kStateShutdown) { return false; }
        bool expired = false;
        const long slice = internal::NextSlice(deadline, infinite, expired);
        if (expired) { return false; }
        FutexWait(h->state, s, slice);
    }
}

// 写一步输入并唤醒 client, 返回本步请求序号
inline auto ServerRequest(Channel &ch, const double *positions,
                          const double *box9, bool want_energy,
                          bool want_forces) -> u32 {
    Header *h = ch.header;
    if (want_energy || want_forces) {
        std::memcpy(Positions(ch), positions,
                    sizeof(double) * 3 * h->num_atoms);
        std::memcpy(h->box, box9, sizeof(double) * 9);
    }
    u32 flags = 0;
    if (want_energy) { flags |= kFlagEnergy; }
    if (want_forces) { flags |= kFlagForces; }
    h->flags = flags;
    const u32 seq = h->request_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    FutexWake(h->request_seq, 1);
    return seq;
}

// 等 client 把 response_seq 追平到 seq; 超时或对方关闭返回 false
inline auto ServerWaitResponse(Channel &ch, u32 seq, long timeout_ms) -> bool {
    Header *h = ch.header;
    const bool infinite = timeout_ms < 0;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(infinite ? 0 : timeout_ms);
    while (true) {
        const u32 cur = h->response_seq.load(std::memory_order_acquire);
        if (cur == seq) { return true; }
        if (h->state.load(std::memory_order_acquire) == kStateShutdown) {
            return false;
        }
        bool expired = false;
        const long slice = internal::NextSlice(deadline, infinite, expired);
        if (expired) { return false; }
        FutexWait(h->response_seq, cur, slice);
    }
}

// --------------------------------------------------------------------
// client 侧
// --------------------------------------------------------------------

inline auto ClientDetach(Channel &ch) -> void {
    if (ch.header != nullptr) {
        munmap(ch.header, ch.map_size);
        ch.header = nullptr;
    }
    if (ch.fd >= 0) {
        close(ch.fd);
        ch.fd = -1;
    }
}

namespace internal {

// 尝试打开并映射通道一次; 成功返回 true
inline auto TryAttach(Channel &ch) -> bool {
    const int fd = shm_open(ch.name.c_str(), O_RDWR, 0600);
    if (fd < 0) { return false; }

    // 先只映射头部, 校验 magic/version 并取 map_size
    std::size_t total = 0;
    bool ok = false;
    struct stat st;
    if (fstat(fd, &st) == 0 &&
        static_cast<std::size_t>(st.st_size) >= kHeaderSize) {
        void *hp = mmap(nullptr, kHeaderSize, PROT_READ | PROT_WRITE,
                        MAP_SHARED, fd, 0);
        if (hp != MAP_FAILED) {
            const auto *head = static_cast<const Header *>(hp);
            total = static_cast<std::size_t>(head->map_size);
            ok = head->magic == kMagic && head->version == kVersion &&
                 head->num_atoms > 0 && head->num_blocks > 0 &&
                 head->num_blocks <= kMaxBlocks && total >= kHeaderSize &&
                 static_cast<std::size_t>(st.st_size) >= total;
            munmap(hp, kHeaderSize);
        }
    }
    if (!ok) {
        close(fd);
        return false;
    }

    void *p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        close(fd);
        return false;
    }
    ch.fd = fd;
    ch.map_size = total;
    ch.header = static_cast<Header *>(p);
    if (!LoadDirectory(ch) || !ValidateStepBlocks(ch)) {
        ClientDetach(ch);
        return false;
    }
    return true;
}

} // namespace internal

// 轮询等待 server 创建通道并 attach; 成功返回已映射的 Channel,
// 超时抛 std::runtime_error
inline auto ClientAttach(const std::string &name, int retries = 600,
                         long sleep_ms = 100) -> Channel {
    Channel ch;
    ch.name = NormalizeName(name);
    const struct timespec ts{sleep_ms / 1000, (sleep_ms % 1000) * 1000000L};

    for (int i = 0; i < retries; ++i) {
        if (internal::TryAttach(ch)) {
            // 标记就绪并唤醒可能在等 client 的 server
            u32 expected = kStateWaitingClient;
            if (ch.header->state.compare_exchange_strong(
                    expected, kStateReady, std::memory_order_acq_rel)) {
                FutexWake(ch.header->state, INT32_MAX);
            }
            if (ch.header->state.load(std::memory_order_acquire) ==
                kStateShutdown) {
                ClientDetach(ch);
                throw std::runtime_error("MLP shm: server already shutdown");
            }
            return ch;
        }
        nanosleep(&ts, nullptr);
    }
    throw std::runtime_error("MLP shm: attach timeout: " + ch.name);
}

// 等一个比 last 更新的 request (last 会被更新为最新序号);
// server 已关闭或超时返回 false。首次调用传 last = 0。
inline auto ClientWaitRequest(Channel &ch, u32 &last, long timeout_ms = -1)
    -> bool {
    Header *h = ch.header;
    const bool infinite = timeout_ms < 0;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(infinite ? 0 : timeout_ms);
    while (true) {
        const u32 cur = h->request_seq.load(std::memory_order_acquire);
        if (cur != last) {
            last = cur;
            return true;
        }
        if (h->state.load(std::memory_order_acquire) == kStateShutdown) {
            return false;
        }
        bool expired = false;
        const long slice = internal::NextSlice(deadline, infinite, expired);
        if (expired) { return false; }
        FutexWait(h->request_seq, cur, slice);
    }
}

// client 把结果写进 header->energy 与 Forces() 之后调用:
// 追平序号并唤醒 server
inline auto ClientRespond(Channel &ch, u32 seq) -> void {
    ch.header->response_seq.store(seq, std::memory_order_release);
    FutexWake(ch.header->response_seq, 1);
}

} // namespace MLPipc

#endif // MLP_IPC_SHM_CHANNEL_H_
