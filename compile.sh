#! /usr/bin/bash
# 编译入口。所有构建目录统一位于 build/ 下：
#   ./compile.sh main        只编 main-nucleic、main-protein（各含 -amoeba）和 main-mm
#   ./compile.sh torch       只编 torch 后端的 client-nucleic-torch、client-protein-torch
#                            与 client-protein-merged
#   ./compile.sh symmetrix   只编 Symmetrix 后端的 client-nucleic-symmetrix
#   ./compile.sh all         全部编译（默认）

set -e

TARGET_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$TARGET_DIR"

TARGET=${1:-all}
case $TARGET in
    main|torch|symmetrix|all) ;;
    *)
        echo "usage: $0 [main|torch|symmetrix|all]" >&2
        exit 1
        ;;
esac

mkdir -p release build

build_main() {
    printf "Before compile main, please check listed env available:
CONDA_PREFIX (with OpenMM C++ headers and libraries)
CC
CXX\n"

    export OPENMM_PLUGIN_DIR=$CONDA_PREFIX/lib/plugins

    cmake -S "$TARGET_DIR" -B build/main \
        -D BUILD_MAIN=ON \
        -D BUILD_TORCH_CLIENT=OFF \
        -D CMAKE_INSTALL_PREFIX="$TARGET_DIR" \
        -D CMAKE_PREFIX_PATH="$CONDA_PREFIX" \
        -D CMAKE_C_COMPILER="$CC" \
        -D CMAKE_CXX_COMPILER="$CXX" \
        -D CMAKE_BUILD_TYPE=Release \
        -D CMAKE_CXX_FLAGS_RELEASE="-O2 -march=native -fopenmp" \
        -D CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-${CUDA_HOME:-${CUDA_PATH:-}}}"
    # install 目标会先执行 preinstall（relink），单独 cmake --install 可能找不到
    # relink 后的库
    cmake --build build/main --target install -j
}

build_torch() {
    printf "Before compile torch client, please check listed env available:
TORCH_HOME (or LIBTORCH_ROOT, or pip torch in CONDA_PREFIX)
CC
CXX\n"

    export LD_LIBRARY_PATH=${TORCH_HOME}/lib:${LD_LIBRARY_PATH:-}

    cmake -S "$TARGET_DIR" -B build/client-torch \
        -D BUILD_MAIN=OFF \
        -D BUILD_TORCH_CLIENT=ON \
        -D CMAKE_INSTALL_PREFIX="$TARGET_DIR" \
        -D CMAKE_PREFIX_PATH="${TORCH_HOME};${CONDA_PREFIX}" \
        -D CMAKE_C_COMPILER="$CC" \
        -D CMAKE_CXX_COMPILER="$CXX" \
        -D CMAKE_BUILD_TYPE=Release \
        -D CMAKE_CXX_FLAGS_RELEASE="-O2 -march=native" \
        -D LIBTORCH_ROOT="$TORCH_HOME"
    cmake --build build/client-torch -j
    cmake --install build/client-torch
}

build_symmetrix() {
    printf "Before compile Symmetrix client, please check listed env available:
SYMMETRIX_CONDA_PREFIX (with CUDA >= 12.2 development files and OpenBLAS)
CC / CXX (GCC 12.x)
CUDACXX (nvcc)\n"

    local symmetrix_prefix=${SYMMETRIX_CONDA_PREFIX:-$CONDA_PREFIX}
    # WSL 会把 Windows 的 /mnt/* 目录追加进 PATH，FindCUDAToolkit 的 find_library
    # 会经 9P 逐个搜索这些目录，configure 因此极慢，这里先去掉
    PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd:)
    export PATH="$symmetrix_prefix/bin:$PATH"

    local cuda_cxx=${CUDACXX:-$symmetrix_prefix/bin/nvcc}
    local symmetrix_root=${SYMMETRIX_ROOT:-$TARGET_DIR/../symmetrix-xl}
    local kokkos_arch=${SYMMETRIX_KOKKOS_ARCH:-AMPERE86}
    local cuda_arch=${SYMMETRIX_CUDA_ARCHITECTURES:-86}

    CONDA_PREFIX="$symmetrix_prefix" \
    cmake -S "$TARGET_DIR" -B build/client-symmetrix \
        -D BUILD_MAIN=OFF \
        -D BUILD_TORCH_CLIENT=OFF \
        -D BUILD_SYMMETRIX_CLIENT=ON \
        -D CMAKE_BUILD_TYPE=Release \
        -D CMAKE_INSTALL_PREFIX="$TARGET_DIR" \
        -D CMAKE_PREFIX_PATH="$symmetrix_prefix" \
        -D CMAKE_C_COMPILER="$CC" \
        -D CMAKE_CXX_COMPILER="$CXX" \
        -D CMAKE_CUDA_COMPILER="$cuda_cxx" \
        -D CMAKE_CUDA_HOST_COMPILER="$CXX" \
        -D CUDAToolkit_ROOT="$symmetrix_prefix" \
        -D SYMMETRIX_ROOT="$symmetrix_root" \
        -D SYMMETRIX_KOKKOS_ARCH="$kokkos_arch" \
        -D SYMMETRIX_CUDA_ARCHITECTURES="$cuda_arch" \
        -D SYMMETRIX_BLAS_LIBRARY="$symmetrix_prefix/lib/libopenblas.so" \
        -D SYMMETRIX_BLAS_INCLUDE_DIR="$symmetrix_prefix/include"
    cmake --build build/client-symmetrix -j"${BUILD_JOBS:-1}"
    cmake -E copy_if_different \
        build/client-symmetrix/client-nucleic-symmetrix \
        release/client-nucleic-symmetrix
}

case $TARGET in
    main)      build_main ;;
    torch)     build_torch ;;
    symmetrix) build_symmetrix ;;
    all)       build_main; build_torch; build_symmetrix ;;
esac
