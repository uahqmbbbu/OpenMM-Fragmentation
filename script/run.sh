#! /usr/bin/bash
set -ue

# 显卡只在下面的 DEVICE 上用。通道名两边都读 inp 的 shm，不用再单独指定。
# 同一台机器并行多个任务时，shm 不能重名。
# 主程序建好 /dev/shm/<shm> 后，第一次算能量或力时等 client，
# 默认 300 秒，可用 MLP_SHM_TIMEOUT_MS（毫秒）修改。client 最多等约 60 秒。

export TORCH_HOME="${TORCH_HOME:-$CONDA_PREFIX/lib/python3.10/site-packages/torch}"
export LD_LIBRARY_PATH="$TORCH_HOME/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OPENMM_PLUGIN_DIR="$CONDA_PREFIX/lib/plugins"

ROOT=$(pwd)/../..
MAIN="${MAIN:-$ROOT/release/main-nucleic}"
BACKEND="${BACKEND:-torch}" # torch 或 symmetrix，决定默认 client 及是否传 --jit-artifact
case "$BACKEND" in
    torch) DEFAULT_CLIENT=client-nucleic ;;
    symmetrix) DEFAULT_CLIENT=client-nucleic-symmetrix ;;
    *) echo "未知 BACKEND=$BACKEND（可选 torch / symmetrix）" >&2; exit 1 ;;
esac
CLIENT="${CLIENT:-$ROOT/release/$DEFAULT_CLIENT}"

PLAT=Reference
THREADS=8

NEED_PREPARE="${NEED_PREPARE:-0}" # 1：运行 prepare_system.py；0：跳过
INPUT=input
AMOEBA_PRM=amoebabio18.prm
FULL_XYZ=full.xyz
FULL_PDB=full.pdb
SOLUTE_XYZ=nucleic.xyz
SOLUTE_PDB=nucleic.pdb

FULL_SYSTEM=ifull.xml
SOLUTE_AMOEBA=inucleic.xml
SOLUTE_AMBER=inucleic-amber.xml
STATE=istate.xml
INTEGRATOR=iintegrator.xml

TRAJ=otraj.dcd
RESTART=orestart.xml

MODEL=model.pt
JIT_ARTIFACT=model.cubin # 仅 BACKEND=symmetrix 时使用
MODEL_KIND=mace
DEVICE=cuda:0
PRECISION=fp32
BATCH=8

if [ "$NEED_PREPARE" -eq 1 ]; then
    python prepare_system.py amoeba $FULL_PDB \
        --solute-amoeba $SOLUTE_PDB \
        --solute-amber $SOLUTE_PDB \
        -i $INPUT \
        --system $FULL_SYSTEM \
        --solute-system $SOLUTE_AMOEBA \
        --long-range-system $SOLUTE_AMBER \
        --state $STATE --integrator $INTEGRATOR
fi

echo "workdir: $(pwd)"
echo "main:    $MAIN"
echo "client:  $CLIENT"

"$MAIN" -p "$PLAT" "$PLAT" -j "$THREADS" "$THREADS" \
    -i "$INPUT" \
    --system "$FULL_SYSTEM" "$SOLUTE_AMOEBA" \
    --solute-system "$SOLUTE_AMBER" \
    --state "$STATE" --integrator "$INTEGRATOR" \
    --md -t "$TRAJ" -r "$RESTART" > log 2>&1 &
main_pid=$!
sleep 5
if ! kill -0 "$main_pid" 2>/dev/null; then
    echo "main-nucleic 已退出，见 log" >&2
    wait "$main_pid"
    exit 1
fi

JIT_ARGS=()
if [ "$BACKEND" = symmetrix ]; then JIT_ARGS=(--jit-artifact "$JIT_ARTIFACT"); fi

"$CLIENT" -i "$INPUT" -m "$MODEL" "${JIT_ARGS[@]}" \
    --model-kind "$MODEL_KIND" --device "$DEVICE" \
    --precision "$PRECISION" --batch "$BATCH" > log.client 2>&1

status=$?
wait "$main_pid"
exit "$status"
