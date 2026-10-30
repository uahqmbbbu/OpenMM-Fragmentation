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

PLAT=Reference                # 自定义 Force 目前只在 Reference 平台注册
THREADS=8                     # 保留 CLI 参数；Reference 平台不使用 CPU 线程数设置

INPUT=input.inp               # --md 要求 inp 中 steps > 0，可用 interval 设置输出间隔
SYSTEM=(full-system.xml nucleic-system.xml)
SOLUTE_SYSTEM=nucleic-system.xml # ModNonbonded/ModAmoeba 独立读取参数的 System
STATE=full-state.xml
INTEGRATOR=integrator.xml
TRAJ=traj.dcd                 # 也支持 .xyz 和 .extxyz
RESTART=restart.xml

MODEL=model.pt                # TorchScript，需带 r_max 与 atomic_numbers
MODEL_KIND=mace               # mace 或 mace-les（也可写 mace_les、maceles）
DEVICE=cuda:0                 # cpu、cuda:0 等
PRECISION=fp32                # fp32 或 fp64
BATCH=8

echo "workdir: $(pwd)"
echo "main:    $MAIN"
echo "client:  $CLIENT"

"$MAIN" -p "$PLAT" "$PLAT" -j "$THREADS" "$THREADS" -i "$INPUT" \
    --system "${SYSTEM[@]}" --solute-system "$SOLUTE_SYSTEM" \
    --state "$STATE" --integrator "$INTEGRATOR" \
    --md -t "$TRAJ" -r "$RESTART" > log 2>&1 &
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
