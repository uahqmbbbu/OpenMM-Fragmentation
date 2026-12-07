#! /usr/bin/bash
# 蛋白分块（ProteinFragment）检查：组成、封端几何、成键项覆盖与报错用例。
# 不属于 CMake 构建产物：本脚本自行编译测试驱动并运行，不需要 libmodifyforce。
# 换机器时只需修改下面的配置区。
set -ue

# ---------------------------- 配置区 ----------------------------
OPENMM_PREFIX="${OPENMM_PREFIX:-/home/uahq/soft/miniconda/envs/frag-openmm}" # 含 OpenMM 头文件与库的 conda 环境
CXX="${CXX:-g++}"

ROOT=$(cd "$(dirname "$0")/../.." && pwd)  # 仓库根目录
HERE="$ROOT/test/protein-fragment"
OUT="${OUT:-$ROOT/build/main/test-protein-fragment}" # 测试可执行文件输出目录

NEED_PREPARE="${NEED_PREPARE:-0}" # 1：用 prepare_system.py 重新生成 System/State/残基信息
# ---------------------------------------------------------------

if [ "$NEED_PREPARE" -eq 1 ]; then
    (cd "$HERE" && python "$ROOT/script/prepare_system.py" openmm protein.pdb \
        -i input --system iprotein.xml --state istate.xml \
        --residue-info iprotein.res)
fi

mkdir -p "$OUT"
"$CXX" -std=c++20 -O2 -Wall \
    "$HERE/check_protein_fragment.cpp" "$ROOT/src/infer/input_builder.cpp" \
    -I"$ROOT/src" -I"$OPENMM_PREFIX/include" -L"$OPENMM_PREFIX/lib" \
    -Wl,-rpath,"$OPENMM_PREFIX/lib" -lOpenMM -o "$OUT/check_protein_fragment"

"$OUT/check_protein_fragment" "$HERE/iprotein.xml" "$HERE/istate.xml" \
    "$HERE/iprotein.res" "$OUT/fragments.xyz"
