#ifndef ENTRANCE_TOPO_SERIALIZE_H_
#define ENTRANCE_TOPO_SERIALIZE_H_

// Topology 的二进制序列化: main (OpenMM 侧) 序列化后经共享内存通道的
// TOPO 块一次性下发, client 反序列化后直接得到分片/修正所需的全部参数。
// 本头不依赖 OpenMM, 两端共用同一份格式代码。
//
// 布局 (本机字节序; 同机 IPC, 无跨端序需求):
//   u32 magic   = "MLPT" (0x4D4C5054)
//   u32 version = 1
//   u32 N       原子数
//   u32 E       exception 数
//   i32 res_idx[N] | i32 type[N]
//   f64 charge[N] | f64 sigma[N] | f64 epsilon[N]
//   E x { i32 p1, i32 p2, f64 charge_prod, f64 epsilon, f64 sigma }
//
// 不序列化字符串字段 (names/res_name/chain): 推理不需要。
// index 字段不序列化: 反序列化时按 0..N-1 重新生成。

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "topology.h"

namespace topo_ser {

using u32 = uint32_t;

constexpr u32 kMagic = 0x4D4C5054; // "MLPT"
constexpr u32 kVersion = 1;
constexpr std::size_t kHeaderSize = 16; // magic/version/N/E

// 每个 exception 的序列化大小: 2*i32 + 3*f64
constexpr std::size_t kExceptionSize = 2 * sizeof(int32_t) + 3 * sizeof(double);

inline auto SerializedSize(std::size_t n, std::size_t num_exceptions)
    -> std::size_t {
    return kHeaderSize + 2 * sizeof(int32_t) * n + 3 * sizeof(double) * n +
           kExceptionSize * num_exceptions;
}

inline auto TopoSerialize(const Topology &topo) -> std::vector<char> {
    const auto n = static_cast<std::size_t>(topo.n);
    const std::size_t num_exceptions = topo.expair.size();
    if (topo.res_idx.size() != n || topo.type.size() != n ||
        topo.charge.size() != n || topo.sigma.size() != n ||
        topo.epsilon.size() != n) {
        throw std::runtime_error("TopoSerialize: inconsistent per-atom arrays");
    }
    if (topo.expair_charge_prod.size() != num_exceptions ||
        topo.expair_epsilon.size() != num_exceptions ||
        topo.expair_sigma.size() != num_exceptions) {
        throw std::runtime_error(
            "TopoSerialize: inconsistent exception arrays");
    }

    std::vector<char> buf(
        SerializedSize(static_cast<std::size_t>(topo.n), topo.expair.size()));
    char *cur = buf.data();
    auto put = [&](const void *src, std::size_t len) {
        std::memcpy(cur, src, len);
        cur += len;
    };
    auto put_u32 = [&](u32 v) { put(&v, sizeof(v)); };

    put_u32(kMagic);
    put_u32(kVersion);
    put_u32(static_cast<u32>(topo.n));
    put_u32(static_cast<u32>(num_exceptions));

    put(topo.res_idx.data(), sizeof(int32_t) * n);
    put(topo.type.data(), sizeof(int32_t) * n);
    put(topo.charge.data(), sizeof(double) * n);
    put(topo.sigma.data(), sizeof(double) * n);
    put(topo.epsilon.data(), sizeof(double) * n);

    for (std::size_t i = 0; i < num_exceptions; ++i) {
        const int32_t p1 = topo.expair[i][0];
        const int32_t p2 = topo.expair[i][1];
        put(&p1, sizeof(p1));
        put(&p2, sizeof(p2));
        put(&topo.expair_charge_prod[i], sizeof(double));
        put(&topo.expair_epsilon[i], sizeof(double));
        put(&topo.expair_sigma[i], sizeof(double));
    }
    return buf;
}

// 反序列化; 数据不完整或格式不符时抛 std::runtime_error
inline auto TopoDeserialize(const void *data, std::size_t size) -> Topology {
    if (size < kHeaderSize) {
        throw std::runtime_error("TopoDeserialize: buffer too small");
    }
    const char *cur = static_cast<const char *>(data);
    const char *const end = cur + size;
    auto take = [&](void *dst, std::size_t len) {
        if (static_cast<std::size_t>(end - cur) < len) {
            throw std::runtime_error("TopoDeserialize: truncated buffer");
        }
        std::memcpy(dst, cur, len);
        cur += len;
    };
    auto take_u32 = [&]() -> u32 {
        u32 v;
        take(&v, sizeof(v));
        return v;
    };

    if (take_u32() != kMagic) {
        throw std::runtime_error("TopoDeserialize: bad magic");
    }
    if (take_u32() != kVersion) {
        throw std::runtime_error("TopoDeserialize: unsupported version");
    }
    const u32 n = take_u32();
    const u32 num_exceptions = take_u32();
    if (SerializedSize(n, num_exceptions) != size) {
        throw std::runtime_error("TopoDeserialize: size mismatch");
    }

    Topology topo;
    topo.n = static_cast<int>(n);
    topo.index.reserve(n);
    topo.res_idx.resize(n);
    topo.type.resize(n);
    topo.charge.resize(n);
    topo.sigma.resize(n);
    topo.epsilon.resize(n);
    for (u32 i = 0; i < n; ++i) { topo.index.push_back(static_cast<int>(i)); }

    take(topo.res_idx.data(), sizeof(int32_t) * n);
    take(topo.type.data(), sizeof(int32_t) * n);
    take(topo.charge.data(), sizeof(double) * n);
    take(topo.sigma.data(), sizeof(double) * n);
    take(topo.epsilon.data(), sizeof(double) * n);

    topo.expair.resize(num_exceptions);
    topo.expair_charge_prod.resize(num_exceptions);
    topo.expair_epsilon.resize(num_exceptions);
    topo.expair_sigma.resize(num_exceptions);
    for (u32 i = 0; i < num_exceptions; ++i) {
        int32_t p1, p2;
        take(&p1, sizeof(p1));
        take(&p2, sizeof(p2));
        topo.expair[i] = {p1, p2};
        take(&topo.expair_charge_prod[i], sizeof(double));
        take(&topo.expair_epsilon[i], sizeof(double));
        take(&topo.expair_sigma[i], sizeof(double));
    }
    return topo;
}

} // namespace topo_ser

using topo_ser::TopoDeserialize;
using topo_ser::TopoSerialize;

#endif // ENTRANCE_TOPO_SERIALIZE_H_
