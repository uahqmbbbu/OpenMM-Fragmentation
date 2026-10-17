#! /usr/bin/bash

printf "Before compile, please check listed env available:
CUDA_HOME
TORCH_HOME
CC
CXX\n"

export OPENMM_PLUGIN_DIR=$CONDA_PREFIX/lib/plugins
export LD_LIBRARY_PATH=$TORCH_HOME/lib:$LD_LIBRARY_PATH

export CUDA_ARCH="70;80;86"
export TORCH_CUDA_ARCH_LIST="7.0 8.0 8.6"

TARGET_DIR=$(cd $(dirname $0); pwd)

# clean build dir
BUILD_DIR="build"
if [ ! -d "$BUILD_DIR" ]; then
    mkdir "$BUILD_DIR"
fi

RELEASE_DIR="release"
if [ -d $RELEASE_DIR ]; then
 	rm -r $RELEASE_DIR/*
else
 	mkdir $RELEASE_DIR
fi


cd $BUILD_DIR
cmake ../ \
    -D CMAKE_INSTALL_PREFIX=$TARGET_DIR \
    -D CMAKE_PREFIX_PATH="$CUDA_HOME;$TORCH_HOME;$CONDA_PREFIX" \
    -D CMAKE_C_COMPILER=$CC \
    -D CMAKE_CXX_COMPILER=$CXX \
    -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_CXX_FLAGS_RELEASE="-O2 -march=native -fopenmp" \
    -D LIBTORCH_ROOT=$TORCH_HOME \
    -D Python3_ROOT_DIR=$CONDA_PREFIX \
    -D CMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -D TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST"

make -j
make install
cd ../
