#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace MLPipc {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 kFlagEnergy = 1u << 0;
constexpr u32 kFlagForces = 1u << 1;

constexpr u32 kStateWaitingClient = 0;
constexpr u32 kStateReady = 1;
constexpr u32 kStateShutdown = 2;

struct Header {
    std::atomic<u32> state;
    std::atomic<u32> request_seq;
    std::atomic<u32> response_seq;
    u32 num_atoms;
    std::atomic<u64> frags_size;
    u32 flags;
    double energy;
};

constexpr u64 DataOffset = sizeof(Header);

constexpr auto TotalSize(u32 num_atoms, u64 frags_size) -> u64 {
    const u64 posforce = 3 * static_cast<u64>(num_atoms) * sizeof(double);
    const u64 initial = frags_size + num_atoms * sizeof(int);
    return DataOffset + (initial > posforce ? initial : posforce);
}

struct Channel {
    int fd{-1};
    std::string name;
    std::size_t map_size{0};
    Header *header{nullptr};
    double *data{nullptr};
    const void *frags{nullptr};
    u32 last_request{0};
    bool is_server{false};

    Channel() = default;
    Channel(const Channel &) = delete;
    auto operator=(const Channel &) -> Channel & = delete;
    Channel(Channel &&) = delete;
    auto operator=(Channel &&) -> Channel & = delete;
    ~Channel();

    auto ResolveAddresses() -> void;
    auto MarkReady() -> void;
    auto Destroy() noexcept -> void;
};

namespace shm {
auto NormalizeName(const std::string &name) -> std::string;
auto Create(const std::string &name, std::size_t size) -> int;
auto Open(const std::string &name) -> int;
auto Unlink(const std::string &name) -> void;
auto Map(int fd, std::size_t size) -> void *;
auto Unmap(void *ptr, std::size_t size) -> void;
} // namespace shm

namespace server {
auto Create(const std::string &name, u32 num_atoms, const void *frags_data,
            std::size_t frags_size, const std::vector<int> &atomic_numbers)
    -> std::unique_ptr<Channel>;
auto Create(const std::string &name, u32 num_atoms,
            const std::vector<char> &frags_blob,
            const std::vector<int> &atomic_numbers)
    -> std::unique_ptr<Channel>;
auto WaitClientReady(Channel &ch, long timeout_ms) -> bool;
auto Request(Channel &ch, const double *positions, bool want_energy,
             bool want_forces) -> void;
auto WaitResponse(Channel &ch, long timeout_ms) -> bool;
} // namespace server

namespace client {
auto Attach(const std::string &name, int retries = 600, long sleep_ms = 100)
    -> std::unique_ptr<Channel>;
auto WaitRequest(Channel &ch, long timeout_ms = -1) -> bool;
auto Respond(Channel &ch) -> void;
} // namespace client

} // namespace MLPipc
