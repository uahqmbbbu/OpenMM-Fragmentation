#pragma once
#ifndef MLP_IPC_SHM_LAYOUT_H_
#define MLP_IPC_SHM_LAYOUT_H_

// MLPForce (OpenMM 侧, server) 与外部 client 之间的共享内存通道协议。
// ====================================================================
// v2: 固定头部 + 块目录 { tag, unit_size, count, offset }
// 新增传输内容 = 新增一个 tag。
// 同步用 header 里两个 futex 序号严格乒乓:
// server 每步写好坐标后 request_seq +1 唤醒 client; client 写回结果
// 后把 response_seq 追平唤醒 server; 等待方 futex 睡眠不占 CPU。
// 目录与静态块 (TOPO) 先于 magic 写完, client 见到 magic 即代表二者完整。
// 数据零拷贝, 单位取 OpenMM 原生: nm, kJ/mol, kJ/mol/nm。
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
//   之后数据块, 各自 64B 对齐:
//                   [kTopo]      u8 x topo_len   序列化拓扑 (见
//                   topo_serialize.h),
//                                                一次性, server 建通道时写
//                   [kPositions] f64 x 3N        server 每步写
//                   [kForces]    f64 x 3N        client 每步写 (全体系力增量)
// state / request_seq / response_seq 均为 32 位原子量。
//
// 本头只含协议常量、内存结构、通道句柄与布局计算, 不依赖任何系统调用,
// 两端共用。

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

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

// 数据块标签, 新增传输内容在此加值; tag 为 32 位协议字段, 基类型保宽
// NOLINTNEXTLINE(performance-enum-size)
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

// shm_open 要求名字以 '/' 开头且不含其他 '/'; 这里补上前导 '/' 并拒绝
// 空名、只有 '/' 以及仍有内部 '/' 的名字
inline auto NormalizeName(const std::string &name) -> std::string {
    if (name.empty()) {
        throw std::runtime_error("MLP shm: channel name is empty");
    }
    const std::string normalized = name.front() == '/' ? name : "/" + name;
    if (normalized.size() == 1 ||
        normalized.find('/', 1) != std::string::npos) {
        throw std::runtime_error("MLP shm: invalid channel name: " + name);
    }
    return normalized;
}

// 通道句柄: header 指向共享内存里的协议头部 (即映射起点), blocks 是
// 建通道/attach 时缓存的目录副本
// 各已知块的地址同时一次性解析成指针存进句柄, 热路径直接读成员
// 指针运算只出现在 internal::PlanLayout / ResolveBlocks

struct Channel {
    int fd{-1};
    std::string name; // 规范化后的名字, 以 '/' 开头

    std::size_t map_size{0};
    Header *header{nullptr};                   // 共享内存中的协议头部
    std::array<DirEntry, kMaxBlocks> blocks{}; // 目录缓存
    u32 num_blocks{0};

    // 预解析的块地址, 由 internal::ResolveBlocks 写入
    void *topo{nullptr};
    std::size_t topo_size{0};
    double *positions{nullptr}; // f64 x 3N
    double *forces{nullptr};    // f64 x 3N

    u32 last_request{0}; // client 侧: 最近一次取走的请求序号

    [[nodiscard]] auto NumAtoms() const -> u32 { return header->num_atoms; }

    [[nodiscard]] auto FindBlock(u32 tag) const -> const DirEntry * {
        for (u32 i = 0; i < num_blocks; ++i) {
            if (blocks[i].tag == tag) { return &blocks[i]; }
        }
        return nullptr;
    }
};

namespace internal {

// 布局规划 (纯计算, 不动共享内存): 按 TOPO -> POSITIONS -> FORCES 摆块,
// 各 64B 对齐, 填好 ch.blocks / ch.num_blocks, 返回总映射字节数。
// server 先调它算出最大占用量, 再一次性申请共享内存。
inline auto PlanLayoutSize(Channel &ch, u32 num_atoms, std::size_t topo_size)
    -> std::size_t {
    const u64 n3 = 3 * static_cast<u64>(num_atoms);
    const u32 num_blocks = topo_size > 0 ? 3 : 2;

    u64 offset =
        AlignUp(kHeaderSize + num_blocks * sizeof(DirEntry), kBlockAlign);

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

    return static_cast<std::size_t>(offset);
}

// 按缓存目录把各已知块解析成句柄里的指针, 建通道/attach 时调一次;
inline auto ResolveBlocks(Channel &ch) -> bool {
    const u64 n3 = 3 * static_cast<u64>(ch.NumAtoms());

    // positions / forces 为必需块 (f64 x 3N), 缺失或规格不符返回 false。
    const DirEntry *pos = ch.FindBlock(static_cast<u32>(BlockTag::kPositions));
    const DirEntry *frc = ch.FindBlock(static_cast<u32>(BlockTag::kForces));
    if (pos == nullptr || frc == nullptr || pos->unit_size != sizeof(double) ||
        frc->unit_size != sizeof(double) || pos->count != n3 ||
        frc->count != n3) {
        return false;
    }

    auto *base = reinterpret_cast<char *>(ch.header);

    if (const DirEntry *topo = ch.FindBlock(static_cast<u32>(BlockTag::kTopo));
        topo != nullptr && topo->unit_size == 1) {
        ch.topo = base + topo->offset;
        ch.topo_size = static_cast<std::size_t>(topo->count);
    }

    ch.positions = reinterpret_cast<double *>(base + pos->offset);

    ch.forces = reinterpret_cast<double *>(base + frc->offset);

    return true;
}

} // namespace internal

} // namespace MLPipc

#endif // MLP_IPC_SHM_LAYOUT_H_
