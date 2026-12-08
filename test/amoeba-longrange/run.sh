#! /usr/bin/bash
# ModAmoeba LongRange 与 OpenMM 原生 AMOEBA 的对照测试。
# 不属于 CMake 构建产物：本脚本自行编译 libmodifyforce、测试驱动并运行。
# 换机器时只需修改下面的配置区。
set -ue

# ---------------------------- 配置区 ----------------------------
OPENMM_PREFIX="${OPENMM_PREFIX:-/home/uahq/soft/miniconda/envs/frag-openmm}" # 含 OpenMM 头文件与库的 conda 环境
CC="${CC:-gcc}"
CXX="${CXX:-g++}"
THREADS="${THREADS:-4}" # OpenMP 线程数

ROOT=$(cd "$(dirname "$0")/../.." && pwd)       # 仓库根目录
RUN01="${RUN01:-$ROOT/test/run01}"              # 含 inucleic.xml 与 istate.xml 的目录
PROTEIN="${PROTEIN:-$ROOT/test/protein-fragment}" # 含 protein.pdb 的目录，用于生成 AMOEBA 测试肽
BUILD_DIR="${BUILD_DIR:-$ROOT/build/main}"      # 与 ./compile.sh main 共用
OUT="${OUT:-$BUILD_DIR/test-amoeba-longrange}" # 测试可执行文件输出目录

NEED_BUILD_LIB="${NEED_BUILD_LIB:-1}" # 1：先配置并编译 libmodifyforce；0：直接使用已有的库
# ---------------------------------------------------------------

# 运行时通过 -rpath 找到 OpenMM 库；不设 LD_LIBRARY_PATH，以免系统 cmake 误用 conda 的 libcurl
export OPENMM_PLUGIN_DIR="$OPENMM_PREFIX/lib/plugins"
export OMP_NUM_THREADS="$THREADS"

if [ "$NEED_BUILD_LIB" -eq 1 ]; then
    # 参数与 compile.sh 的 build_main 一致，只编译 modifyforce 相关目标
    cmake -S "$ROOT" -B "$BUILD_DIR" \
        -D BUILD_MAIN=ON \
        -D BUILD_TORCH_CLIENT=OFF \
        -D CMAKE_INSTALL_PREFIX="$ROOT" \
        -D CMAKE_PREFIX_PATH="$OPENMM_PREFIX" \
        -D CMAKE_C_COMPILER="$CC" \
        -D CMAKE_CXX_COMPILER="$CXX" \
        -D CMAKE_BUILD_TYPE=Release \
        -D CMAKE_CXX_FLAGS_RELEASE="-O2 -march=native -fopenmp" \
        -D CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-${CUDA_HOME:-${CUDA_PATH:-}}}" \
        > /dev/null
    # 找不到 OpenMMCUDA 时没有 modifyforce_cuda 目标，测试只跑 Reference
    TARGETS="modifyforce"
    if cmake --build "$BUILD_DIR" --target help | grep modifyforce_cuda > /dev/null; then
        TARGETS="$TARGETS modifyforce_cuda"
    fi
    cmake --build "$BUILD_DIR" --target $TARGETS -j
fi

mkdir -p "$OUT"
"$CXX" -std=c++20 -O2 -fopenmp \
    "$ROOT/test/amoeba-longrange/check_mod_amoeba.cpp" \
    "$BUILD_DIR/libmodifyforce.a" \
    -I"$ROOT/src" -I"$ROOT/src/openmmapi/include" \
    -I"$OPENMM_PREFIX/include" -L"$OPENMM_PREFIX/lib" \
    -Wl,-rpath,"$OPENMM_PREFIX/lib" -Wl,-rpath,"$BUILD_DIR" \
    -lOpenMMAmoeba -lOpenMM -ldl -o "$OUT/check_mod_amoeba"

# 蛋白测试肽的 AMOEBA 溶质 System（含 X-PRO 的 1-5 原子对），只生成一次
PROTEIN_OUT="$OUT/protein-amoeba"
if [ ! -f "$PROTEIN_OUT/isolute.xml" ]; then
    mkdir -p "$PROTEIN_OUT"
    printf '%s\n' "AMOEBA test peptide" "pdc = 0, nonbonded = nocutoff," \
        "amoebaff = amoeba2018.xml," > "$PROTEIN_OUT/input"
    (cd "$PROTEIN_OUT" && "$OPENMM_PREFIX/bin/python" \
        "$ROOT/script/prepare_system.py" amoeba "$PROTEIN/protein.pdb" \
        --solute-amoeba "$PROTEIN/protein.pdb" -i input --system ifull.xml \
        --solute-system isolute.xml --state istate.xml \
        --residue-info iprotein.res)
fi

echo "run01: $RUN01"
echo "protein: $PROTEIN_OUT"
"$OUT/check_mod_amoeba" "$RUN01" "$PROTEIN_OUT"
