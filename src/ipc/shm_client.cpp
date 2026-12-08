#include <algorithm>
#include <cstring>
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
                // 只接入等待 client 的通道：上次异常退出的 main 留下的旧通道
                // （已就绪、已关闭或 client 出错）跳过，等 main 重新创建
                if (ch->header != nullptr &&
                    ch->header->frags_size.load(std::memory_order_acquire) >
                        0 &&
                    ch->header->state.load(std::memory_order_acquire) ==
                        kStateWaitingClient) {
                    ch->ResolveAddresses();
                    ch->header->client_pid.store(
                        static_cast<u32>(getpid()), std::memory_order_release);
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

auto ReportError(Channel &ch, const std::string &message) noexcept -> void {
    Header *h = ch.header;
    if (h == nullptr) { return; }
    // 数据区此时只存放坐标、力或片段数据，出错后 main 不再使用，可以覆盖
    const std::size_t capacity = ch.map_size - DataOffset;
    if (capacity == 0) { return; }
    const std::size_t length = std::min(message.size(), capacity - 1);
    auto *text = reinterpret_cast<char *>(ch.data);
    std::memcpy(text, message.data(), length);
    text[length] = '\0';
    h->state.store(kStateClientError, std::memory_order_release);
    FutexWake(h->state, INT32_MAX);
    FutexWake(h->request_seq, INT32_MAX);
    FutexWake(h->response_seq, INT32_MAX);
}

} // namespace MLPipc::client
