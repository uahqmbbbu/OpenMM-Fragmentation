#include "shm_channel.h"

#include <cerrno>
#include <cstring>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace MLPipc::shm {

auto NormalizeName(const std::string &name) -> std::string {
    return name.front() == '/' ? name : "/" + name;
}

auto Create(const std::string &name, std::size_t size) -> int {
    const std::string normalized = NormalizeName(name);
    
    shm_unlink(normalized.c_str());
    const int fd = shm_open(normalized.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0) {
        throw std::runtime_error("MLP shm: shm_open " + normalized +
                                 " failed: " + std::strerror(errno));
    }
    
    if (ftruncate(fd, static_cast<off_t>(size)) != 0) {
        const std::string err = std::strerror(errno);
        close(fd);
        shm_unlink(normalized.c_str());
        throw std::runtime_error("MLP shm: ftruncate failed: " + err);
    }
    return fd;
}

auto Open(const std::string &name) -> int {
    return shm_open(NormalizeName(name).c_str(), O_RDWR, 0600);
}

auto Unlink(const std::string &name) -> void {
    shm_unlink(NormalizeName(name).c_str());
}

auto Map(int fd, std::size_t size) -> void * {
    void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    return p == MAP_FAILED ? nullptr : p;
}

auto Unmap(void *ptr, std::size_t size) -> void {
    if (ptr != nullptr) { munmap(ptr, size); }
}

} // namespace MLPipc::shm
