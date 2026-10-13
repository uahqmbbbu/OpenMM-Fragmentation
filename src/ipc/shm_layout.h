#pragma once
#ifndef MLP_IPC_SHM_LAYOUT_H_
#define MLP_IPC_SHM_LAYOUT_H_

// MLPForce (OpenMM 侧, server) 与外部 client 的共享内存通道协议 v3。
//
// 公有部分只有 64B 头部; 之后是自由空间, 各项位置由下方偏移常量与
// TotalSize() 给出, 两侧共用同一份定义。单位取 OpenMM 原生:
// nm, kJ/mol, kJ/mol/nm。
//
// 头部 (state / request_seq / response_seq 为 32 位原子量, 作 futex 字):
//   magic / version;
//   state: 0 等 client, 1 就绪, 2 server 已关闭;
//   request_seq:  server 每步写好输入后 +1, 唤醒 client;
//   response_seq: client 写回结果后追平 request_seq, 唤醒 server;
//   num_atoms = N, 本通道实际传输的原子数, 即拓扑前缀 necessary_n
//              (不是 OpenMM 全体系粒子数); topo_size = 拓扑 blob 字节数 (0 =
//              无)。
//
// 自由空间 (序号乒乓保证任何时刻只有一个属主, 故可就地覆盖对方已读的):
//   +0   u32 flags (server 写) | f64 energy (client 写), 同一 8B
//   +8   f64 box[9] (server 写)
//   +80  f64[3N]: 只含这 N 个原子; server 写 positions, client 消费后就地写
//   forces;
//        topo 与之同起点 (TopoOffset), server 建通道时写入, client
//        attach 时读走后该区域才被覆盖, 故 client 先反序列化再 MarkReady
//
// 本头只含协议常量、头部结构、偏移常量与通道句柄基座, 无系统调用。

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace MLPipc {

using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 kMagic = 0x4D4C5031; // "MLP1"
constexpr u32 kVersion = 3;
constexpr u64 kHeaderSize = 64;

constexpr u32 kFlagEnergy = 1u << 0;
constexpr u32 kFlagForces = 1u << 1;

constexpr u32 kStateWaitingClient = 0;
constexpr u32 kStateReady = 1;
constexpr u32 kStateShutdown = 2;

struct Header {
    u32 magic;
    u32 version;
    std::atomic<u32> state;
    std::atomic<u32> request_seq;
    std::atomic<u32> response_seq;
    u32 num_atoms;
    u64 topo_size;
    u64 reserved[4]; // 32 -> 64
};
static_assert(sizeof(Header) == kHeaderSize, "protocol header must be 64B");

constexpr u64 FlagsOffset = kHeaderSize;
constexpr u64 EnergyOffset = kHeaderSize;
constexpr u64 BoxOffset = kHeaderSize + 8;
constexpr u64 PosForceOffset = kHeaderSize + 80;
// topo 与 posforce 缓冲同起点重叠: client attach 时解析走后, 该区域被覆盖
constexpr u64 TopoOffset = PosForceOffset;

// 通道句柄基座: header 指向共享内存里的协议头部 (即映射起点)。
// 基座析构不解映射, 释放由派生类 (shm_server.h / shm_client.h) 按侧负责
struct Channel {
    Channel() = default;
    ~Channel() = default;

    // 禁止拷贝
    Channel(const Channel &) = delete;
    auto operator=(const Channel &) -> Channel & = delete;

    // 只移动, 不释放旧资源
    Channel(Channel &&o) noexcept
        : fd(std::exchange(o.fd, -1)), name(std::move(o.name)),
          map_size(std::exchange(o.map_size, 0)),
          header(std::exchange(o.header, nullptr)) {}

    auto operator=(Channel &&o) noexcept -> Channel & {
        fd = std::exchange(o.fd, -1);
        name = std::move(o.name);
        map_size = std::exchange(o.map_size, 0);
        header = std::exchange(o.header, nullptr);
        return *this;
    }

    int fd{-1};
    std::string name; // 规范化后的名字, 以 '/' 开头
    std::size_t map_size{0};

    Header *header{nullptr}; // 共享内存中的协议头部 (即映射起点)
};

// 全量字节数: topo blob 与 posforce 缓冲从同一起点重叠, 映射取较大者。
// num_atoms 就是前缀长度, posforce 为 3*num_atoms*8; 无 topo 时映射退化为
// posforce 长度。server 建通道时先算它, 一次 ftruncate 到位
constexpr auto TotalSize(u32 num_atoms, u64 topo_size) -> u64 {
    const u64 posforce = 3 * static_cast<u64>(num_atoms) * 8;
    return PosForceOffset + (topo_size > posforce ? topo_size : posforce);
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

} // namespace MLPipc

#endif // MLP_IPC_SHM_LAYOUT_H_
