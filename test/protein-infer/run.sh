#! /usr/bin/bash
# 蛋白片段模型推理（client-protein-torch）检查：能量量级、两条计算路径一致、
# 边数溢出后重新录图、分批无关、有限差分。
# 复用 test/protein-fragment 的 17 残基肽；本脚本自行编译充当 main 一侧的测试
# 驱动，client 需先用 ./compile.sh torch 编译。换机器时只需修改下面的配置区。
set -ue

# ---------------------------- 配置区 ----------------------------
OPENMM_PREFIX="${OPENMM_PREFIX:-/home/uahq/soft/miniconda/envs/frag-openmm}" # 含 OpenMM 头文件与库的 conda 环境
CXX="${CXX:-g++}"
MODEL_PREFIX="${MODEL_PREFIX:?set MODEL_PREFIX to the directory holding ACE-NME/lammps-infer.pt, ALA/lammps-infer.pt, ... (e.g. /path/to/models_by_HotPP)}"
DEVICE="${DEVICE:-cpu}" # client 的 torch 设备，如 cuda:0

ROOT=$(cd "$(dirname "$0")/../.." && pwd)  # 仓库根目录
DATA="$ROOT/test/protein-fragment"         # 体系、State 与残基信息
CLIENT="${CLIENT:-$ROOT/release/client-protein-torch}"
OUT="${OUT:-$ROOT/build/main/test-protein-infer}" # 测试可执行文件与中间文件目录
# ---------------------------------------------------------------

mkdir -p "$OUT"
"$CXX" -std=c++20 -O2 -Wall \
    "$ROOT/test/protein-infer/check_protein_infer.cpp" \
    "$ROOT/src/ipc/shm_os.cpp" "$ROOT/src/ipc/shm_channel.cpp" \
    "$ROOT/src/ipc/shm_server.cpp" \
    -I"$ROOT/src" -I"$OPENMM_PREFIX/include" -L"$OPENMM_PREFIX/lib" \
    -Wl,-rpath,"$OPENMM_PREFIX/lib" -lOpenMM -lrt -pthread \
    -o "$OUT/check_protein_infer"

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
# 参数：标题、精度、batch、client 的附加选项（可为空）、对计算路径的要求，
# 其余参数交给驱动。路径要求只在 CUDA 设备上检查（数值比较在逐次调用路径上
# 也能通过，必须另外确认确实走了 CUDA Graph）：
#   -         不检查
#   graph     首次请求录图成功，且之后没有退回逐次调用
#   overflow  同 graph，且边数溢出后重新录图成功
# 函数在 || 右侧调用时 set -e 不生效，驱动与 client 的退出码逐个检查
run_case() {
    local title=$1 precision=$2 batch=$3 options=$4 expect=$5
    shift 5
    echo "######## $title (precision $precision, batch $batch, $DEVICE${options:+, $options})"
    # shellcheck disable=SC2086 # options 按空白拆成多个参数
    "$CLIENT" -i "$OUT/input" -m "$MODEL_PREFIX" --device "$DEVICE" \
        --precision "$precision" --batch "$batch" $options \
        > "$OUT/client.log" 2>&1 &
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
            "no fallback to one call per chunk" || ok=1
        if [ "$expect" = overflow ]; then
            expect_line yes "re-recording the CUDA graph" \
                "edge count exceeded the cap" || ok=1
            expect_line yes "^CUDA graph re-recorded:" \
                "CUDA graph re-recorded" || ok=1
        fi
    fi
    return "$ok"
}

# 参考结果用逐次调用路径（边只取截断内的原子对，调用模型自带的 forward）；
# CUDA 设备上其余各例默认走 CUDA Graph 路径，与之比较即检查两条路径一致。
# --squeeze 把构型压缩到边数超过首次定下的上限，检查溢出后重新录图并重算
status=0
run_case "reference, one call per fragment" fp64 1 --no-cuda-graph - \
    --write "$REF" --squeeze 0.9 || status=1
run_case "default path, edge overflow" fp64 1 "" overflow --compare "$REF" \
    --squeeze 0.9 || status=1
run_case "uneven batches + finite difference" fp64 5 "" graph \
    --compare "$REF" --fd ACE,GLY,PRO,NME || status=1
run_case "fp32 smoke test" fp32 64 "" graph || status=1

# client 出错（模型不存在）时驱动应立即收到 client 的错误信息，而不是等满超时
echo "######## client error is reported to main"
"$CLIENT" -i "$OUT/input" -m "$OUT/no-such-model-dir" --device "$DEVICE" \
    > "$OUT/client-error.log" 2>&1 &
client_pid=$!
begin=$SECONDS
if "$OUT/check_protein_infer" "$DATA/iprotein.xml" "$DATA/istate.xml" \
    "$DATA/iprotein.res" "$SHM" > "$OUT/driver-error.log" 2>&1; then
    echo "[FAIL] driver succeeded with a missing model"
    status=1
elif grep -q "client error: .*no-such-model-" "$OUT/driver-error.log" &&
    [ $((SECONDS - begin)) -lt 60 ]; then
    echo "[PASS] $(grep -o 'client error: [^(]*' "$OUT/driver-error.log")"
else
    echo "[FAIL] client error not reported:"
    cat "$OUT/driver-error.log"
    status=1
fi
wait "$client_pid" || true
client_pid=""

[ "$status" -eq 0 ] && echo "ALL OK" || echo "SOME CASES FAILED"
exit "$status"
