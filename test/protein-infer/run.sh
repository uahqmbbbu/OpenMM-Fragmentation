#! /usr/bin/bash
# 蛋白片段模型推理检查，覆盖两个 client：
#   client-protein-torch（基础版，逐类调用原模型）：能量量级、分批无关、有限差分
#   client-protein-merged（加速版，21 类合成一个网络）：与基础版结果一致、边数
#     溢出后重新划分并录图、分多块、不录图时结果相同、有限差分、原模型与合并
#     文件不符时报错
#   两个 client 的 fp32 结果与 fp64 参考相差都在 fp32 的舍入以内
# 复用 test/protein-fragment 的 17 残基肽；本脚本自行编译充当 main 一侧的测试
# 驱动，client 需先用 ./compile.sh torch 编译。合并文件不存在时用
# script/hotpp_merge.py 导出（需要带 torch 的 python）。换机器时只需修改下面的
# 配置区。
set -ue

# ---------------------------- 配置区 ----------------------------
OPENMM_PREFIX="${OPENMM_PREFIX:-/home/uahq/soft/miniconda/envs/frag-openmm}" # 含 OpenMM 头文件与库的 conda 环境
CXX="${CXX:-g++}"
MODEL_PREFIX="${MODEL_PREFIX:?set MODEL_PREFIX to the directory holding ACE-NME/lammps-infer.pt, ALA/lammps-infer.pt, ... (e.g. /path/to/models_by_HotPP)}"
DEVICE="${DEVICE:-cpu}" # client 的 torch 设备，如 cuda:0
PYTHON="${PYTHON:-$OPENMM_PREFIX/bin/python}" # 导出合并文件用

ROOT=$(cd "$(dirname "$0")/../.." && pwd)  # 仓库根目录
DATA="$ROOT/test/protein-fragment"         # 体系、State 与残基信息
CLIENT="${CLIENT:-$ROOT/release/client-protein-torch}"
MERGED_CLIENT="${MERGED_CLIENT:-$ROOT/release/client-protein-merged}"
OUT="${OUT:-$ROOT/build/main/test-protein-infer}" # 测试可执行文件与中间文件目录
MERGED="${MERGED:-$OUT/hotpp-merged.pt}"          # 合并文件，不存在时导出
# ---------------------------------------------------------------

mkdir -p "$OUT"
"$CXX" -std=c++20 -O2 -Wall \
    "$ROOT/test/protein-infer/check_protein_infer.cpp" \
    "$ROOT/src/ipc/shm_os.cpp" "$ROOT/src/ipc/shm_channel.cpp" \
    "$ROOT/src/ipc/shm_server.cpp" \
    -I"$ROOT/src" -I"$OPENMM_PREFIX/include" -L"$OPENMM_PREFIX/lib" \
    -Wl,-rpath,"$OPENMM_PREFIX/lib" -lOpenMM -lrt -pthread \
    -o "$OUT/check_protein_infer"

if [ ! -f "$MERGED" ]; then
    echo "######## exporting the merged network to $MERGED"
    "$PYTHON" "$ROOT/script/hotpp_merge.py" export "$MODEL_PREFIX" \
        --merged "$MERGED"
fi

SHM="protein-infer-$$"
# inp 的第一行是标题，不解析
printf 'protein inference test\nshm = %s,\n' "$SHM" > "$OUT/input"
REF="$OUT/reference.bin"

client_pid=""
cleanup() { [ -n "$client_pid" ] && kill "$client_pid" 2>/dev/null || true; }
trap cleanup EXIT

# client 输出中应有（或不应有）的行
expect_line() {
    local want=$1 pattern=$2 what=$3
    if grep -q -- "$pattern" "$OUT/client.log"; then
        [ "$want" = yes ] && echo "[PASS] $what" && return 0
    else
        [ "$want" = no ] && echo "[PASS] $what" && return 0
    fi
    echo "[FAIL] $what"
    return 1
}

# 启动 client 后运行驱动；驱动结束时关闭共享内存，client 随之退出。
# 参数：标题、client 的命令行（按空白拆分，含 client 本身）、对加速版计算方式
# 的要求，其余参数交给驱动。要求只在 CUDA 设备上检查（数值比较在不录图时也能
# 通过，必须另外确认确实录了图）：
#   -         不检查
#   graph     首次请求录图成功，且之后没有退回直接计算
#   overflow  同 graph，且边数溢出后重新划分、重新录图成功
# 函数在 || 右侧调用时 set -e 不生效，驱动与 client 的退出码逐个检查
run_case() {
    local title=$1 command=$2 expect=$3
    shift 3
    echo "######## $title ($DEVICE)"
    # shellcheck disable=SC2086 # command 按空白拆成多个参数
    $command -i "$OUT/input" --device "$DEVICE" > "$OUT/client.log" 2>&1 &
    client_pid=$!
    local driver_status=0 client_status=0 ok=0
    "$OUT/check_protein_infer" "$DATA/iprotein.xml" "$DATA/istate.xml" \
        "$DATA/iprotein.res" "$SHM" "$@" || driver_status=$?
    wait "$client_pid" || client_status=$?
    client_pid=""
    echo "---- client output"
    cat "$OUT/client.log"
    echo "----"
    if [ "$driver_status" -ne 0 ]; then
        echo "[FAIL] driver exited with $driver_status"
        ok=1
    fi
    if [ "$client_status" -ne 0 ]; then
        echo "[FAIL] client exited with $client_status"
        ok=1
    fi
    if [ "$expect" != - ] && [[ "$DEVICE" == cuda* ]]; then
        expect_line yes "^CUDA graph recorded:" "CUDA graph recorded" || ok=1
        expect_line no "CUDA graph disabled" \
            "no fallback to running the network directly" || ok=1
        if [ "$expect" = overflow ]; then
            expect_line yes "re-planning" "edge count exceeded the cap" || ok=1
            expect_line yes "^CUDA graph re-recorded" \
                "CUDA graph re-recorded" || ok=1
        fi
    fi
    return "$ok"
}

# client 出错时驱动应立即收到 client 的错误信息，而不是等满超时。
# 参数：标题、client 的命令行、错误信息中应有的内容（grep -E）
run_error_case() {
    local title=$1 command=$2 pattern=$3
    echo "######## $title"
    # shellcheck disable=SC2086
    $command -i "$OUT/input" --device "$DEVICE" > "$OUT/client-error.log" 2>&1 &
    client_pid=$!
    local begin=$SECONDS ok=0
    if "$OUT/check_protein_infer" "$DATA/iprotein.xml" "$DATA/istate.xml" \
        "$DATA/iprotein.res" "$SHM" > "$OUT/driver-error.log" 2>&1; then
        echo "[FAIL] driver succeeded although the client should fail"
        ok=1
    elif grep -qE "client error: .*$pattern" "$OUT/driver-error.log" &&
        [ $((SECONDS - begin)) -lt 60 ]; then
        echo "[PASS] $(grep -o 'client error: [^(]*' "$OUT/driver-error.log")"
    else
        echo "[FAIL] client error not reported:"
        cat "$OUT/driver-error.log"
        ok=1
    fi
    wait "$client_pid" || true
    client_pid=""
    return "$ok"
}

BASIC="$CLIENT -m $MODEL_PREFIX"
FAST="$MERGED_CLIENT -m $MODEL_PREFIX --merged $MERGED"
status=0

# 参考结果：基础版，fp64，每批一个片段。--squeeze 另算一个压缩构型
run_case "basic: reference, one fragment per call" \
    "$BASIC --precision fp64 --batch 1" - \
    --write "$REF" --squeeze 0.9 || status=1
run_case "basic: uneven batches + finite difference" \
    "$BASIC --precision fp64 --batch 5" - \
    --compare "$REF" --fd ACE,GLY,PRO,NME || status=1
run_case "basic: fp32, close to the fp64 reference" \
    "$BASIC --precision fp32 --batch 64" - \
    --compare "$REF" --fp32 --squeeze 0.9 || status=1

# 加速版与基础版的参考结果比较。压缩构型的边数超过首次定下的上限，检查溢出后
# 重新划分、重新录图并重算
run_case "merged: same as basic, edge overflow" "$FAST --precision fp64" \
    overflow --compare "$REF" --squeeze 0.9 || status=1
run_case "merged: several blocks + finite difference" \
    "$FAST --precision fp64 --max-edges 1500 --tile 16" graph \
    --compare "$REF" --fd ACE,GLY,PRO,NME || status=1
run_case "merged: run directly, without CUDA graph" \
    "$FAST --precision fp64 --no-cuda-graph" - --compare "$REF" || status=1
run_case "merged: fp32, close to the fp64 reference, edge overflow" \
    "$FAST --precision fp32" overflow --compare "$REF" --fp32 --squeeze 0.9 \
    || status=1

run_error_case "basic: missing model directory" \
    "$CLIENT -m $OUT/no-such-model-dir" "no-such-model-" || status=1
# 原模型目录里换掉一个模型：加速版应拒绝不是由这套原模型导出的合并文件
FAKE="$OUT/changed-models"
rm -rf "$FAKE"
mkdir -p "$FAKE"
for dir in "$MODEL_PREFIX"/*/; do ln -s "$dir" "$FAKE/$(basename "$dir")"; done
rm "$FAKE/ALA"
mkdir "$FAKE/ALA"
ln -s "$MODEL_PREFIX/GLY/lammps-infer.pt" "$FAKE/ALA/lammps-infer.pt"
run_error_case "merged: original models changed after export" \
    "$MERGED_CLIENT -m $FAKE --merged $MERGED" "differs from the model" \
    || status=1

[ "$status" -eq 0 ] && echo "ALL OK" || echo "SOME CASES FAILED"
exit "$status"
