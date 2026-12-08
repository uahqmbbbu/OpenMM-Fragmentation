#include <cstring>
#include <stdexcept>
#include <string>

#include "shm_channel.h"
#include "shm_futex.h"

namespace MLPipc::server {

auto Create(const std::string &name, u32 num_atoms, const void *frags_data,
            std::size_t frags_size, const std::vector<int> &atomic_numbers)
    -> std::unique_ptr<Channel> {
    if (atomic_numbers.size() != num_atoms) {
        throw std::runtime_error(
            "MLP shm: atomic number count does not match atom count");
    }
    auto ch = std::make_unique<Channel>();
    ch->is_server = true;
    ch->name = shm::NormalizeName(name);
    ch->map_size = TotalSize(num_atoms, frags_size);
    ch->fd = shm::Create(ch->name, ch->map_size);
    ch->header = static_cast<Header *>(shm::Map(ch->fd, ch->map_size));
    if (ch->header == nullptr) {
        ch->Destroy();
        throw std::runtime_error("MLP shm: mmap failed");
    }
    ch->ResolveAddresses();

    Header *h = ch->header;
    h->state = kStateWaitingClient;
    h->request_seq = 0;
    h->response_seq = 0;
    h->num_atoms = num_atoms;
    h->flags = 0;
    h->client_pid = 0;
    h->energy = 0.0;
    std::memcpy(ch->data, frags_data, frags_size);
    auto *atomic_numbers_destination =
        reinterpret_cast<char *>(ch->data) + frags_size;
    std::memcpy(atomic_numbers_destination, atomic_numbers.data(),
                atomic_numbers.size() * sizeof(int));
    h->frags_size.store(frags_size, std::memory_order_release);
    return ch;
}

auto Create(const std::string &name, u32 num_atoms,
            const std::vector<char> &frags_blob,
            const std::vector<int> &atomic_numbers)
    -> std::unique_ptr<Channel> {
    return Create(name, num_atoms, frags_blob.data(), frags_blob.size(),
                  atomic_numbers);
}

auto WaitClientReady(Channel &ch, long timeout_ms) -> bool {
    return internal::WaitOn(
        ch.header, ch.header->state, timeout_ms,
        [](u32 state) { return state == kStateReady; }, true);
}

auto Request(Channel &ch, const double *positions, bool want_energy,
             bool want_forces) -> void {
    Header *h = ch.header;
    h->flags =
        (want_energy ? kFlagEnergy : 0) | (want_forces ? kFlagForces : 0);
    if (want_energy || want_forces) {
        std::memcpy(ch.data, positions, sizeof(double) * 3 * h->num_atoms);
    }

    h->request_seq.fetch_add(1, std::memory_order_acq_rel);
    FutexWake(h->request_seq, 1);
}

auto WaitResponse(Channel &ch, long timeout_ms) -> bool {
    const u32 seq = ch.header->request_seq.load(std::memory_order_acquire);
    return internal::WaitOn(
        ch.header, ch.header->response_seq, timeout_ms,
        [seq](u32 cur) { return cur == seq; }, true);
}

auto FailureReason(const Channel &ch) -> std::string {
    const Header *h = ch.header;
    const u32 state = h->state.load(std::memory_order_acquire);
    if (state == kStateClientError) {
        const auto *message = reinterpret_cast<const char *>(ch.data);
        const std::size_t capacity = ch.map_size - DataOffset;
        return "client error: " +
               std::string(message, strnlen(message, capacity));
    }
    if (internal::ClientGone(*h)) {
        return "client process " + std::to_string(h->client_pid.load()) +
               " exited without reporting an error";
    }
    if (state == kStateShutdown) { return "channel shut down"; }
    return {};
}

} // namespace MLPipc::server
