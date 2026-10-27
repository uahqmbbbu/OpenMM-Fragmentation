#include "shm_channel.h"

#include <stdexcept>

#include <unistd.h>

#include "shm_futex.h"

namespace MLPipc {

Channel::~Channel() { Destroy(); }

auto Channel::ResolveAddresses() -> void {
    auto *base = reinterpret_cast<char *>(header);
    data = reinterpret_cast<double *>(base + DataOffset);
    frags = base + DataOffset;
}

auto Channel::MarkReady() -> void {
    u32 expected = kStateWaitingClient;
    if (header->state.compare_exchange_strong(expected, kStateReady,
                                              std::memory_order_acq_rel)) {
        FutexWake(header->state, INT32_MAX);
    }
    if (header->state.load(std::memory_order_acquire) == kStateShutdown) {
        Destroy();
        throw std::runtime_error("MLP shm: server already shutdown");
    }
}

auto Channel::Destroy() noexcept -> void {
    if (header != nullptr && is_server) {
        header->state.store(kStateShutdown, std::memory_order_release);
        FutexWake(header->state, INT32_MAX);
        FutexWake(header->request_seq, INT32_MAX);
        FutexWake(header->response_seq, INT32_MAX);
    }
    if (header != nullptr) {
        shm::Unmap(header, map_size);
        header = nullptr;
    }
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
    if (is_server && !name.empty()) { shm::Unlink(name); }
    data = nullptr;
    frags = nullptr;
}

} // namespace MLPipc
