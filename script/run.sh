#! /usr/bin/bash

# 显卡只在下面的 DEVICE 上用。通道名两边都读 inp 的 shm，不用再单独指定。
# 同一台机器并行多个任务时，shm 不能重名。
# 主程序建好 /dev/shm/<shm> 后，第一次算能量或力时等 client，
# 默认 300 秒，可用 MLP_SHM_TIMEOUT_MS（毫秒）修改。client 最多等约 60 秒。

export TORCH_HOME="${TORCH_HOME:-$CONDA_PREFIX/lib/python3.10/site-packages/torch}"
export LD_LIBRARY_PATH="$TORCH_HOME/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OPENMM_PLUGIN_DIR="$CONDA_PREFIX/lib/plugins"

ROOT=$(cd "$(dirname "$0")/.."; pwd)
MAIN="${MAIN:-$ROOT/release/main-nucleic}"
CLIENT="${CLIENT:-$ROOT/release/client-nucleic}"

MODE=--md                     # --md 或 --sp；--md 要求 inp 里 steps > 0
PLAT=CPU                      # main 的 OpenMM 平台：CPU 上其他力走多线程，MLP 力走 Reference kernel
THREADS=8                     # CPU 平台线程数，与 SLURM 的 --cpus-per-task 对齐；<=0 用 OpenMM 默认

INPUT=input.inp
STRUCT=(struct.pdb)          # 一个结构文件，或 (mol.parm7 mol.rst7)
TRAJ=traj.dcd                 # .dcd / .xyz / .extxyz
RESTART=restart.xml           # 动力学每个 interval 覆盖写出

MODEL=model.pt                # TorchScript，需带 r_max 与 atomic_numbers
MODEL_KIND=mace               # mace 或 mace-les（也可写 mace_les、maceles）
DEVICE=cuda:0                 # cpu、cuda:0 等
PRECISION=fp32                # fp32 或 fp64
BATCH=8


# 续跑时给 main 加上 --state "$RESTART"。只给 --state 时，用它做初始状态，
# 体系和积分器仍按结构文件和 inp 重新生成。三个 XML 都有的话改用
# --system --state --integ，不再内嵌 Python 建体系。

echo "workdir: $(pwd)"
echo "main:    $MAIN"
echo "client:  $CLIENT"

"$MAIN" "$MODE" -p "$PLAT" -j "$THREADS" -i "$INPUT" -s "${STRUCT[@]}" -t "$TRAJ" -r "$RESTART" > log 2>&1 &
main_pid=$!
sleep 5
if ! kill -0 "$main_pid" 2>/dev/null; then
    echo "main-nucleic 已退出，见 log" >&2
    wait "$main_pid"
    exit 1
fi

"$CLIENT" -i "$INPUT" -m "$MODEL" \
    --model-kind "$MODEL_KIND" --device "$DEVICE" \
    --precision "$PRECISION" --batch "$BATCH" > log.client 2>&1

status=$?
wait "$main_pid"
exit "$status"
