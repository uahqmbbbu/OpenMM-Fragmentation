#ifndef TOPOLOGY_TOPO_SERIALIZE_H_
#define TOPOLOGY_TOPO_SERIALIZE_H_

// Topology 的二进制序列化: main (OpenMM 侧) 序列化后经共享内存通道的
// TOPO 块一次性下发, client 反序列化后直接得到分片/修正所需的参数。
// 本头不依赖 OpenMM, 两端共用同一份格式代码。通道只把它当不透明 blob。
//
// topo.n 是全体系原子数, 原样写入、原样读回。逐原子数组、names 和
// exception 只含前缀 [0, necessary_n)。通道头 num_atoms 等于 necessary_n,
// 坐标和力也只传这一段, 不另记一份原子数。
//
// 布局 (本机字节序; 同机 IPC, 无跨端序需求), version = 4:
//   u32 magic   = "MLPT" (0x4D4C5054)
//   u32 version = 4
//   u32 n               全体系原子数
//   u32 necessary_n     前缀长度
//   u32 E               保留的 exception 数
//   u32 reserved = 0    补齐到 24B, 让后面的 f64 保持 8 字节对齐
//   i32 res_idx[necessary_n] | i32 type[necessary_n]
//   f64 charge[necessary_n] | f64 sigma[necessary_n] | f64 epsilon[necessary_n]
//   E x { i32 p1, i32 p2, f64 charge_prod, f64 epsilon, f64 sigma }
//   necessary_n x { u32 len, char bytes[len] }  // names, 无结尾 NUL
//   u32 R
//   R x { i32 begin, i32 end }  // 0-based 残基闭区间, 与 ParseRegions 一致
//
// 不序列化: index (反序列化时按 0..necessary_n-1 重建), res_name, chain,
// 以及下标 >= necessary_n 的原子与碰到它们的 exception。

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "topology.h"

namespace topo_ser {

using u32 = uint32_t;

constexpr u32 kMagic = 0x4D4C5054; // "MLPT"
constexpr u32 kVersion = 4;
constexpr std::size_t kHeaderSize =
    24; // magic/version/n/necessary_n/E/reserved

// 每个 exception 的序列化大小: 2*i32 + 3*f64
constexpr std::size_t kExceptionSize = 2 * sizeof(int32_t) + 3 * sizeof(double);

struct TopoCounts {
    int n{0};
    int necessary_n{0};
};

// 反序列化结果。regions 是 0-based 残基闭区间。
struct TopoData {
    Topology topo;
    std::vector<std::pair<int, int>> regions;
};

// 只读 24B 头, 后面的数组不动。通道坐标/力用 necessary_n。
//   +0  magic | +4 version | +8 n | +12 necessary_n | +16 E | +20 reserved
inline auto TopoSerializedCounts(const void *data, std::size_t size)
    -> TopoCounts {
    if (data == nullptr || size < kHeaderSize) {
        throw std::runtime_error("TopoSerializedCounts: buffer too small");
    }

    const auto *cur = static_cast<const char *>(data);
    u32 magic = 0;
    u32 version = 0;
    u32 full = 0;
    u32 nec = 0;
    u32 reserved = 0;
    std::memcpy(&magic, cur, sizeof(magic));
    std::memcpy(&version, cur + 4, sizeof(version));
    std::memcpy(&full, cur + 8, sizeof(full));
    std::memcpy(&nec, cur + 12, sizeof(nec));
    std::memcpy(&reserved, cur + 20, sizeof(reserved));

    if (magic != kMagic) {
        throw std::runtime_error("TopoSerializedCounts: bad magic");
    }
    if (version != kVersion) {
        throw std::runtime_error("TopoSerializedCounts: unsupported version");
    }
    if (reserved != 0) {
        throw std::runtime_error("TopoSerializedCounts: bad reserved");
    }
    if (full == 0 || full > static_cast<u32>(INT32_MAX) || nec == 0 ||
        nec > full) {
        throw std::runtime_error(
            "TopoSerializedCounts: atom count out of range");
    }

    return TopoCounts{static_cast<int>(full), static_cast<int>(nec)};
}

// name_bytes 只计字符, 不含每条名字前面的 u32 长度。n 这里是前缀长度。
// 区间个数那个 u32 总是计入; num_regions 只计后面的 (begin, end) 对。
inline auto SerializedSize(std::size_t nec, std::size_t num_exceptions,
                           std::size_t name_bytes, std::size_t num_regions)
    -> std::size_t {
    return kHeaderSize + 2 * sizeof(int32_t) * nec + 3 * sizeof(double) * nec +
           kExceptionSize * num_exceptions + sizeof(u32) * nec + name_bytes +
           sizeof(u32) + 2 * sizeof(int32_t) * num_regions;
}

// 写入顺序 (nec = necessary_n, 前缀外的 exception 已丢掉):
//   +0   u32 magic | version | n | necessary_n | E | 0
//   +24  i32 res_idx[nec] | i32 type[nec]
//        f64 charge[nec] | sigma[nec] | epsilon[nec]
//        E x { i32 p1, p2, f64 charge_prod, epsilon, sigma }
//        nec x { u32 len, char bytes[len] }   // 无结尾 NUL
//        u32 R | R x { i32 begin, i32 end }
inline auto TopoSerialize(const Topology &topo,
                          const std::vector<std::pair<int, int>> &regions)
    -> std::vector<char> {

    const auto n = static_cast<std::size_t>(topo.n);
    const int nec_i = topo.necessary_n;
    const auto n_nec = static_cast<std::size_t>(nec_i);
    const std::size_t num_exceptions = topo.expair.size();

    // 防御性代码
    if (topo.n <= 0 || nec_i <= 0 || static_cast<std::size_t>(nec_i) > n) {
        throw std::runtime_error("TopoSerialize: atom count out of range");
    }
    if (topo.res_idx.size() != n || topo.type.size() != n ||
        topo.charge.size() != n || topo.sigma.size() != n ||
        topo.epsilon.size() != n || topo.names.size() != n) {
        throw std::runtime_error("TopoSerialize: inconsistent per-atom arrays");
    }
    if (topo.expair_charge_prod.size() != num_exceptions ||
        topo.expair_epsilon.size() != num_exceptions ||
        topo.expair_sigma.size() != num_exceptions) {
        throw std::runtime_error(
            "TopoSerialize: inconsistent exception arrays");
    }
    if (regions.empty()) {
        throw std::runtime_error("TopoSerialize: no regions");
    }
    if (regions.size() > std::numeric_limits<u32>::max()) {
        throw std::runtime_error("TopoSerialize: too many regions");
    }
    int max_res = topo.res_idx.front();
    for (int res : topo.res_idx) {
        if (res > max_res) { max_res = res; }
    }
    for (const auto &region : regions) {
        if (region.first < 0 || region.second < region.first ||
            region.second > max_res) {
            throw std::runtime_error("TopoSerialize: region out of range");
        }
    }

    auto in_prefix = [nec_i](int p1, int p2) {
        return p1 >= 0 && p2 >= 0 && p1 < nec_i && p2 < nec_i;
    };

    std::size_t nexpair_kept = 0;
    for (const auto &pair : topo.expair) {
        if (in_prefix(pair[0], pair[1])) { ++nexpair_kept; }
    }

    std::size_t length_name = 0;
    for (std::size_t i = 0; i < n_nec; ++i) {
        const auto len = topo.names[i].size();
        if (len > std::numeric_limits<u32>::max()) {
            throw std::runtime_error("TopoSerialize: atom name too long");
        }
        length_name += len;
    }

    std::vector<char> buf(
        SerializedSize(n_nec, nexpair_kept, length_name, regions.size()));
    char *cur = buf.data();
    auto put = [&](const void *src, std::size_t len) {
        std::memcpy(cur, src, len);
        cur += len;
    };
    auto put_u32 = [&](u32 v) { put(&v, sizeof(v)); };

    put_u32(kMagic);
    put_u32(kVersion);
    put_u32(static_cast<u32>(topo.n));
    put_u32(static_cast<u32>(nec_i));
    put_u32(static_cast<u32>(nexpair_kept));
    put_u32(0);

    put(topo.res_idx.data(), sizeof(int32_t) * n_nec);
    put(topo.type.data(), sizeof(int32_t) * n_nec);
    put(topo.charge.data(), sizeof(double) * n_nec);
    put(topo.sigma.data(), sizeof(double) * n_nec);
    put(topo.epsilon.data(), sizeof(double) * n_nec);

    for (std::size_t i = 0; i < num_exceptions; ++i) {
        const int p1 = topo.expair[i][0];
        const int p2 = topo.expair[i][1];
        if (!in_prefix(p1, p2)) { continue; }
        const int32_t q1 = p1;
        const int32_t q2 = p2;
        put(&q1, sizeof(q1));
        put(&q2, sizeof(q2));
        put(&topo.expair_charge_prod[i], sizeof(double));
        put(&topo.expair_epsilon[i], sizeof(double));
        put(&topo.expair_sigma[i], sizeof(double));
    }

    for (std::size_t i = 0; i < n_nec; ++i) {
        const auto &name = topo.names[i];
        put_u32(static_cast<u32>(name.size()));
        if (!name.empty()) { put(name.data(), name.size()); }
    }

    put_u32(static_cast<u32>(regions.size()));
    for (const auto &region : regions) {
        const int32_t res_begin = region.first;
        const int32_t res_end = region.second;
        put(&res_begin, sizeof(res_begin));
        put(&res_end, sizeof(res_end));
    }
    return buf;
}

// 按 TopoSerialize 的同一顺序读回; 不完整或格式不符时抛 std::runtime_error。
// topo.n 为全体系原子数; 逐原子数组长度是 necessary_n。
//   +0   u32 magic | version | n | necessary_n | E | 0
//   +24  i32 res_idx[nec] | i32 type[nec]
//        f64 charge[nec] | sigma[nec] | epsilon[nec]
//        E x { i32 p1, p2, f64 charge_prod, epsilon, sigma }
//        nec x { u32 len, char bytes[len] }
//        u32 R | R x { i32 begin, i32 end }
inline auto TopoDeserialize(const void *data, std::size_t size) -> TopoData {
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

    // 校验性代码
    if (take_u32() != kMagic) {
        throw std::runtime_error("TopoDeserialize: bad magic");
    }
    if (take_u32() != kVersion) {
        throw std::runtime_error("TopoDeserialize: unsupported version");
    }
    const u32 full = take_u32();
    const u32 nec = take_u32();
    const u32 num_exceptions = take_u32();
    if (take_u32() != 0) {
        throw std::runtime_error("TopoDeserialize: bad reserved");
    }
    if (full == 0 || full > static_cast<u32>(INT32_MAX) || nec == 0 ||
        nec > full) {
        throw std::runtime_error("TopoDeserialize: atom count out of range");
    }
    // 名字字符数此时未知; 先保证定长段 (含每条名字的 u32 长度和区间个数) 放得下
    if (size < SerializedSize(nec, num_exceptions, 0, 0)) {
        throw std::runtime_error("TopoDeserialize: truncated buffer");
    }

    TopoData decoded;
    Topology &topo = decoded.topo;
    topo.n = static_cast<int>(full);
    topo.necessary_n = static_cast<int>(nec);
    topo.index.reserve(nec);
    topo.res_idx.resize(nec);
    topo.type.resize(nec);
    topo.charge.resize(nec);
    topo.sigma.resize(nec);
    topo.epsilon.resize(nec);
    topo.names.resize(nec);

    for (u32 i = 0; i < nec; ++i) { topo.index.push_back(static_cast<int>(i)); }
    take(topo.res_idx.data(), sizeof(int32_t) * nec);
    take(topo.type.data(), sizeof(int32_t) * nec);
    take(topo.charge.data(), sizeof(double) * nec);
    take(topo.sigma.data(), sizeof(double) * nec);
    take(topo.epsilon.data(), sizeof(double) * nec);

    topo.expair.resize(num_exceptions);
    topo.expair_charge_prod.resize(num_exceptions);
    topo.expair_epsilon.resize(num_exceptions);
    topo.expair_sigma.resize(num_exceptions);
    for (u32 i = 0; i < num_exceptions; ++i) {
        int32_t p1, p2;
        take(&p1, sizeof(p1));
        take(&p2, sizeof(p2));
        if (p1 < 0 || p2 < 0 || static_cast<u32>(p1) >= nec ||
            static_cast<u32>(p2) >= nec) {
            throw std::runtime_error(
                "TopoDeserialize: exception atom out of prefix");
        }
        topo.expair[i] = {p1, p2};
        take(&topo.expair_charge_prod[i], sizeof(double));
        take(&topo.expair_epsilon[i], sizeof(double));
        take(&topo.expair_sigma[i], sizeof(double));
    }

    for (u32 i = 0; i < nec; ++i) {
        const u32 len = take_u32();
        topo.names[i].resize(len);
        if (len > 0) { take(topo.names[i].data(), len); }
    }

    int max_res = topo.res_idx.front();
    for (int res : topo.res_idx) {
        if (res > max_res) { max_res = res; }
    }
    const u32 num_regions = take_u32();
    if (num_regions == 0) {
        throw std::runtime_error("TopoDeserialize: no regions");
    }
    if (static_cast<std::size_t>(num_regions) >
        static_cast<std::size_t>(end - cur) / (2 * sizeof(int32_t))) {
        throw std::runtime_error("TopoDeserialize: truncated buffer");
    }

    decoded.regions.reserve(num_regions);
    for (u32 i = 0; i < num_regions; ++i) {
        int32_t res_begin = 0;
        int32_t res_end = 0;
        take(&res_begin, sizeof(res_begin));
        take(&res_end, sizeof(res_end));
        if (res_begin < 0 || res_end < res_begin || res_end > max_res) {
            throw std::runtime_error("TopoDeserialize: region out of range");
        }
        decoded.regions.emplace_back(res_begin, res_end);
    }
    if (cur != end) {
        throw std::runtime_error("TopoDeserialize: size mismatch");
    }
    return decoded;
}

} // namespace topo_ser

using topo_ser::TopoCounts;
using topo_ser::TopoData;
using topo_ser::TopoDeserialize;
using topo_ser::TopoSerialize;
using topo_ser::TopoSerializedCounts;

#endif // TOPOLOGY_TOPO_SERIALIZE_H_
