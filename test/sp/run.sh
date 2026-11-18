#! /usr/bin/bash
set -ue

export TORCH_HOME="${TORCH_HOME:-$CONDA_PREFIX/lib/python3.10/site-packages/torch}"
export LD_LIBRARY_PATH="$TORCH_HOME/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OPENMM_PLUGIN_DIR="$CONDA_PREFIX/lib/plugins"

ROOT='/home/uahq/source/OpenMM-Fragmentation'
MAIN="${MAIN:-$ROOT/release/main-nucleic}"
CLIENT="${CLIENT:-$ROOT/release/client-nucleic-symmetrix}"

PLAT=CUDA
THREADS=4

NEED_PREPARE="${NEED_PREPARE:-0}" # 1：运行 prepare_system.py；0：跳过
INPUT=input
AMOEBA_PRM=amoebabio18.prm
FULL_XYZ=2oj7-01.xyz
FULL_PDB=2oj7-01.pdb
SOLUTE_XYZ=2oj7-nuc.xyz
SOLUTE_PDB=2oj7-nuc.pdb

FULL_SYSTEM=ifull.xml
SOLUTE_AMOEBA=inucleic.xml
SOLUTE_AMBER=inucleic-amber.xml
STATE=istate.xml
INTEGRATOR=iintegrator.xml

TRAJ=osp.extxyz
RESTART=orestart.xml

MODEL='../24m10_stagetwo.json'
MODEL_KIND=mace
DEVICE=cuda:0
PRECISION=fp32
BATCH=11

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
    --sp -t "$TRAJ" -r "$RESTART" > log 2>&1 &
main_pid=$!
sleep 5
if ! kill -0 "$main_pid" 2>/dev/null; then
    echo "main-nucleic 已退出，见 log" >&2
    wait "$main_pid"
    exit 1
fi

"$CLIENT" -i "$INPUT" -m "$MODEL" --jit-artifact ../jit-symmetrix/24m10_stagetwo_sm89_fp32.cubin \
#"$CLIENT" -i "$INPUT" -m "$MODEL" \
    --model-kind "$MODEL_KIND" --device "$DEVICE" \
    --precision "$PRECISION" --batch "$BATCH" > log.client 2>&1

status=$?
wait "$main_pid"
exit "$status"
