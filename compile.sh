#! /usr/bin/bash
# 编译入口。main 与 client 是同一个 CMake 工程里由开关隔离的两个目标:
# 配 main 需要 OpenMM C++ 环境, 可选 CUDAToolkit_ROOT/CUDA_HOME/CUDA_PATH；
# 配 client 不需要 OpenMM/Python 环境。
# 用法:
#   ./compile.sh main     只编 main-nucleic  (XML-only OpenMM)
#   ./compile.sh client   只编 client-nucleic (只链 libtorch)
#   ./compile.sh all      两个都编 (默认)

set -e

TARGET_DIR=$(cd $(dirname $0); pwd)
cd $TARGET_DIR

TARGET=${1:-all}
case $TARGET in
    main|client|all) ;;
    *)
        echo "usage: $0 [main|client|all]" >&2
        exit 1
        ;;
esac

if [ ! -d release ]; then
    mkdir release
fi

build_main() {
    printf "Before compile main, please check listed env available:
CONDA_PREFIX (with OpenMM C++ headers and libraries)
CC
CXX\n"

    export OPENMM_PLUGIN_DIR=$CONDA_PREFIX/lib/plugins

    mkdir -p build-main
    cd build-main
    cmake .. \
        -D BUILD_MAIN=ON \
        -D BUILD_CLIENT=OFF \
        -D CMAKE_INSTALL_PREFIX=$TARGET_DIR \
        -D CMAKE_PREFIX_PATH="$CONDA_PREFIX" \
        -D CMAKE_C_COMPILER=$CC \
        -D CMAKE_CXX_COMPILER=$CXX \
        -D CMAKE_BUILD_TYPE=Release \
        -D CMAKE_CXX_FLAGS_RELEASE="-O2 -march=native -fopenmp" \
        -D CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-${CUDA_HOME:-${CUDA_PATH:-}}}"
    make -j
    make install
    cd ..
}

build_client() {
    printf "Before compile client, please check listed env available:
TORCH_HOME (or LIBTORCH_ROOT, or pip torch in CONDA_PREFIX)
CC
CXX\n"

    export LD_LIBRARY_PATH=$TORCH_HOME/lib:$LD_LIBRARY_PATH

    mkdir -p build-client
    cd build-client
    cmake .. \
        -D BUILD_MAIN=OFF \
        -D BUILD_CLIENT=ON \
        -D CMAKE_INSTALL_PREFIX=$TARGET_DIR \
        -D CMAKE_PREFIX_PATH="$TORCH_HOME;$CONDA_PREFIX" \
        -D CMAKE_C_COMPILER=$CC \
        -D CMAKE_CXX_COMPILER=$CXX \
        -D CMAKE_BUILD_TYPE=Release \
        -D CMAKE_CXX_FLAGS_RELEASE="-O2 -march=native" \
        -D LIBTORCH_ROOT=$TORCH_HOME
    make -j
    make install
    cd ..
}

case $TARGET in
    main)   build_main ;;
    client) build_client ;;
    all)    build_main; build_client ;;
esac
