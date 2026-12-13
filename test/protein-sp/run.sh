#! /usr/bin/bash
# main-protein + 蛋白片段 client 端到端：真空中的测试肽，完整体系即溶质，
# 体系、State 与残基信息取自 test/protein-fragment。默认用基础版
# client-protein-torch；设置 MERGED（合并文件，见 README）时改用加速版
# client-protein-merged，BATCH 不再起作用。
#   MODE=frames（默认）：多帧单点，按 force group 输出能量；此时 standard 与
#     ModMM 应正好抵消，ModMLP 为片段模型的总能量
#   MODE=md：按 input 的 steps 跑几步 MD
# 换机器时只需修改下面的配置区。
set -ue

# ---------------------------- 配置区 ----------------------------
MODEL_PREFIX="${MODEL_PREFIX:?set MODEL_PREFIX to the directory holding ACE-NME/lammps-infer.pt, ALA/lammps-infer.pt, ... (e.g. /path/to/models_by_HotPP)}"
MODE="${MODE:-frames}"
DEVICE="${DEVICE:-cpu}"     # client 的 torch 设备，如 cuda:0
PRECISION="${PRECISION:-fp64}"
BATCH="${BATCH:-64}"
MERGED="${MERGED:-}"        # 合并文件；设置时用 client-protein-merged
PLAT=Reference
THREADS=4

ROOT=$(cd "$(dirname "$0")/../.." && pwd)  # 仓库根目录
HERE="$ROOT/test/protein-sp"
DATA="$ROOT/test/protein-fragment"
MAIN="${MAIN:-$ROOT/release/main-protein}"
if [ -n "$MERGED" ]; then
    CLIENT="${CLIENT:-$ROOT/release/client-protein-merged}"
    CLIENT_ARGS=(--merged "$MERGED")
else
    CLIENT="${CLIENT:-$ROOT/release/client-protein-torch}"
    CLIENT_ARGS=(--batch "$BATCH")
fi
OUT="${OUT:-$ROOT/build/main/test-protein-sp}" # 输出目录
# ---------------------------------------------------------------

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OPENMM_PLUGIN_DIR="$CONDA_PREFIX/lib/plugins"
mkdir -p "$OUT"
cd "$OUT"

case "$MODE" in
    frames)
        echo "$DATA/istate.xml" > frames.txt
        RUN_ARGS=(--sp --frames frames.txt -e energies.txt -f forces.bin) ;;
    md) RUN_ARGS=(--md -t traj.xyz -r restart.xml) ;;
    *) echo "未知 MODE=$MODE（可选 frames / md）" >&2; exit 1 ;;
esac

"$CLIENT" -i "$HERE/input" -m "$MODEL_PREFIX" --device "$DEVICE" \
    --precision "$PRECISION" "${CLIENT_ARGS[@]}" > log.client 2>&1 &
client_pid=$!

status=0
"$MAIN" -p "$PLAT" "$PLAT" -j "$THREADS" "$THREADS" -i "$HERE/input" \
    --system "$DATA/iprotein.xml" "$DATA/iprotein.xml" \
    --solute-system "$DATA/iprotein.xml" \
    --residue-info "$DATA/iprotein.res" \
    --state "$DATA/istate.xml" --integrator "$HERE/iintegrator.xml" \
    "${RUN_ARGS[@]}" 2>&1 | tee log || status=1
wait "$client_pid" || status=1

[ "$MODE" = frames ] && cat energies.txt
exit "$status"
