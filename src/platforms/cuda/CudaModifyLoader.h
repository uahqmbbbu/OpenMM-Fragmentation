#pragma once

#include <dlfcn.h>

#include <stdexcept>
#include <string>

inline auto RegisterCudaModifyKernels() -> void {
    static void *handle = [] {
        void *library =
            dlopen("libmodifyforce_cuda.so", RTLD_NOW | RTLD_GLOBAL);
        if (library == nullptr) {
            throw std::runtime_error("Cannot load libmodifyforce_cuda.so: " +
                                     std::string(dlerror()));
        }
        return library;
    }();

    const auto register_kernels = reinterpret_cast<void (*)()>(
        dlsym(handle, "registerCudaModifyKernelFactories"));
    if (register_kernels == nullptr) {
        throw std::runtime_error(
            "libmodifyforce_cuda.so has no CUDA kernel registration entry");
    }
    register_kernels();
}
