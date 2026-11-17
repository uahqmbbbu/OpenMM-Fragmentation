#include <ctime>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

#include "shm_channel.h"
#include "shm_futex.h"

namespace MLPipc::client {

auto Attach(const std::string &name, int retries, long sleep_ms)
    -> std::unique_ptr<Channel> {
    auto ch = std::make_unique<Channel>();
    ch->name = shm::NormalizeName(name);
    const struct timespec ts{.tv_sec = sleep_ms / 1000,
                             .tv_nsec = (sleep_ms % 1000) * 1000000L};

    for (int i = 0; i < retries; ++i) {
        ch->fd = shm::Open(ch->name);
        if (ch->fd >= 0) {
            struct stat st;
            if (fstat(ch->fd, &st) == 0 &&
                static_cast<std::size_t>(st.st_size) >= sizeof(Header)) {
                ch->map_size = static_cast<std::size_t>(st.st_size);
                ch->header =
                    static_cast<Header *>(shm::Map(ch->fd, ch->map_size));
                if (ch->header != nullptr &&
                    ch->header->frags_size.load(std::memory_order_acquire) >
                        0) {
                    ch->ResolveAddresses();
                    return ch;
                }
            }
            ch->Destroy();
        }
        nanosleep(&ts, nullptr);
    }
    throw std::runtime_error("MLP shm: attach timeout: " + ch->name);
}

auto WaitRequest(Channel &ch, long timeout_ms) -> bool {
    return internal::WaitOn(ch.header, ch.header->request_seq, timeout_ms,
                            [&ch](u32 cur) {
                                if (cur == ch.last_request) { return false; }
                                ch.last_request = cur;
                                return true;
                            });
}

auto Respond(Channel &ch) -> void {
    ch.header->response_seq.store(ch.last_request, std::memory_order_release);
    FutexWake(ch.header->response_seq, 1);
}

} // namespace MLPipc::client
