#pragma once
#ifndef MLP_IPC_SHM_OS_H_
#define MLP_IPC_SHM_OS_H_

// 共享内存的 OS 原语层: 申请 / 映射 / 释放, 不含任何协议逻辑。

#include <cerrno>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "shm_layout.h"

namespace MLPipc::internal {

// 映射已有对象的指定区间; 失败返回 nullptr
inline auto MapRegion(int fd, std::size_t size) -> void * {
    void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    return p == MAP_FAILED ? nullptr : p;
}

// 创建并映射一个全新的共享内存对象
// 返回 { fd, 映射起点 }, 失败清理后抛 std::runtime_error
inline auto MapFresh(const std::string &name, std::size_t size)
    -> std::pair<int, void *> {
    // 先清掉上次残留的同名对象, 再 O_EXCL 创建
    shm_unlink(name.c_str());

    const int fd = shm_open(name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);

    if (fd < 0) {
        throw std::runtime_error("MLP shm: shm_open " + name +
                                 " failed: " + std::strerror(errno));
    }

    // 逐步获取, 任一步失败都落到下面同一个清理出口
    const char *step = "ftruncate";

    if (ftruncate(fd, static_cast<off_t>(size)) == 0) {
        step = "mmap";
        void *p = MapRegion(fd, size);

        if (p != nullptr) { return {fd, p}; }
    }

    const std::string err = std::strerror(errno);
    close(fd);
    shm_unlink(name.c_str());
    throw std::runtime_error(std::string("MLP shm: ") + step +
                             " failed: " + err);
}

// 解除映射并关闭 fd (不 unlink 名字; 名字的生命周期归 server 管)
inline auto UnmapHandle(Channel &ch) -> void {
    if (ch.header != nullptr) {
        munmap(ch.header, ch.map_size);
        ch.header = nullptr;
    }
    if (ch.fd >= 0) {
        close(ch.fd);
        ch.fd = -1;
    }
}

} // namespace MLPipc::internal

#endif // MLP_IPC_SHM_OS_H_
