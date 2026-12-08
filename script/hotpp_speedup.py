#!/usr/bin/env python
"""HotPP 蛋白片段模型推理加速的原型测量（见 PROTEIN_INFER_SPEEDUP.md）。

片段是合成的：6 A 立方体内随机放 22 个原子（间距 >= 1 A），元素按固定模式
填充，只用于计时与一致性检查，不代表真实构型。

  pad    补齐截断外原子对后，能量与力是否与只用截断内原子对一致（CPU，fp64）
  batch  单个模型的耗时随每次调用片段数的变化
  graph  多类模型录成一张 CUDA Graph，与逐个调用比较耗时与结果

示例（MODELS 为 models_by_HotPP 目录）：
  python script/hotpp_speedup.py pad   $MODELS --kinds ACE-NME,ALA,TRP,CYS
  python script/hotpp_speedup.py batch $MODELS --kinds ALA --precision fp32
  python script/hotpp_speedup.py graph $MODELS --kinds all --frags 1 \\
      --streams 4 --edges cut
"""
import argparse
import os
import time

import torch

ATOMS = 22
SPECIES = [0, 1, 1, 3, 2, 0]  # H C C O N H …，元素序号 H/C/N/O/S = 0…4
DTYPES = {"fp32": torch.float32, "fp64": torch.float64}


def synthetic_positions(count, generator):
    frags = []
    for _ in range(count):
        points = []
        while len(points) < ATOMS:
            p = torch.rand(3, generator=generator, dtype=torch.float64) * 6.0
            if all((p - q).norm() > 1.0 for q in points):
                points.append(p)
        frags.append(torch.stack(points))
    return torch.stack(frags)  # [count, ATOMS, 3]


def make_input(model, count, device, dtype, edges, generator):
    """edges: cut = 只取截断内原子对；all = 全部有序原子对（固定形状）"""
    pos = synthetic_positions(count, generator).to(device, dtype)
    eye = torch.eye(ATOMS, dtype=torch.bool, device=device)
    if edges == "cut":
        d = (pos.unsqueeze(2) - pos.unsqueeze(1)).pow(2).sum(-1)
        pairs = ((d < float(model.cutoff) ** 2) & ~eye).nonzero()
    else:
        pairs = (~eye).expand(count, ATOMS, ATOMS).nonzero()
    offset = pairs[:, 0] * ATOMS
    species = torch.tensor(SPECIES * 4, device=device)[:ATOMS].repeat(count)
    return {
        "pos": pos.reshape(-1, 3).contiguous(),
        "species": species,
        "i": (offset + pairs[:, 1]).contiguous(),
        "j": (offset + pairs[:, 2]).contiguous(),
        "batch": torch.arange(count, device=device).repeat_interleave(ATOMS),
        "frags": count,
    }


def call(model, x, own_sum):
    """own_sum=False：模型自带 forward；True：calculate + 自己求和、求力
    （forward 的按片段求和会把片段数取回 CPU，无法录进 CUDA Graph）"""
    coordinate = x["pos"].detach().requires_grad_(True)
    data = {"coordinate": coordinate, "atomic_number": x["species"],
            "idx_i": x["i"], "idx_j": x["j"], "ghost_neigh": x["j"],
            "batch": x["batch"]}
    if not own_sum:
        out = model(data, ["energy", "forces"], False)
        return out["energy_p"], out["forces_p"]
    site = model.calculate(data)["site_energy"]
    energy = torch.zeros(x["frags"], dtype=site.dtype, device=site.device)
    energy.index_add_(0, x["batch"], site)
    (grad,) = torch.autograd.grad([site.sum()], [coordinate])
    return energy, -grad


def max_diff(outputs_a, outputs_b):
    return max(max((a[0] - b[0]).abs().max().item(),
                   (a[1] - b[1]).abs().max().item())
               for a, b in zip(outputs_a, outputs_b))


def timed(function, device, repeat=10):
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    for _ in range(3):
        function()
    sync()
    start = time.perf_counter()
    for _ in range(repeat):
        function()
    sync()
    return (time.perf_counter() - start) / repeat * 1e3


def load(args, kind, device, dtype):
    path = os.path.join(args.models, kind, "lammps-infer.pt")
    return torch.jit.load(path, map_location=device).to(dtype).eval()


def cmd_pad(args, kinds):
    generator = torch.Generator().manual_seed(1)
    for kind in kinds:
        model = load(args, kind, "cpu", torch.float64)
        g_state = generator.get_state()
        cut = make_input(model, 1, "cpu", torch.float64, "cut", generator)
        generator.set_state(g_state)
        full = make_input(model, 1, "cpu", torch.float64, "all", generator)
        a = call(model, cut, False)
        b = call(model, full, False)
        print(f"{kind:8s} edges {len(cut['i'])} vs {len(full['i'])}: "
              f"|dE| {(a[0] - b[0]).abs().max().item():.2e} eV, "
              f"max |dF| {(a[1] - b[1]).abs().max().item():.2e} eV/A")


def cmd_batch(args, kinds, dtype):
    generator = torch.Generator().manual_seed(0)
    for kind in kinds:
        model = load(args, kind, args.device, dtype)
        for count in args.counts:
            x = make_input(model, count, args.device, dtype, args.edges,
                           generator)
            ms = timed(lambda: call(model, x, False), args.device)
            print(f"{kind:8s} {args.precision} frags {count:4d} "
                  f"edges/frag {len(x['i']) / count:5.1f}: "
                  f"{ms:8.2f} ms/call, {ms / count:7.3f} ms/frag")


def cmd_graph(args, kinds, dtype):
    if not args.device.startswith("cuda"):
        raise SystemExit("graph needs a CUDA device")
    generator = torch.Generator().manual_seed(0)
    models = [load(args, kind, args.device, dtype) for kind in kinds]
    inputs = [make_input(m, args.frags, args.device, dtype, args.edges,
                         generator) for m in models]
    run_all = lambda own: [call(m, x, own) for m, x in zip(models, inputs)]

    reference = run_all(False)
    eager_ms = timed(lambda: run_all(False), args.device)
    own_diff = max_diff(run_all(True), reference)

    # 先在另一条 stream 上预热，再把全部类别录进一张图
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            run_all(True)
    torch.cuda.current_stream().wait_stream(warm)

    graph = torch.cuda.CUDAGraph()
    side = [torch.cuda.Stream() for _ in range(args.streams)]
    with torch.cuda.graph(graph):
        if args.streams == 1:
            outputs = run_all(True)
        else:
            capture = torch.cuda.current_stream()
            outputs = []
            for index, (m, x) in enumerate(zip(models, inputs)):
                stream = side[index % args.streams]
                stream.wait_stream(capture)
                with torch.cuda.stream(stream):
                    outputs.append(call(m, x, True))
            for stream in side:
                capture.wait_stream(stream)

    graph.replay()
    torch.cuda.synchronize()
    same_diff = max_diff(outputs, reference)
    # 改坐标后 replay，确认图读取的是静态输入张量中的新坐标
    for x in inputs:
        x["pos"].add_(0.01 * torch.randn_like(x["pos"]))
    graph.replay()
    moved_diff = max_diff(outputs, run_all(False))
    graph_ms = timed(graph.replay, args.device)

    print(f"{args.precision} kinds {len(kinds)} frags/kind {args.frags} "
          f"edges/frag {len(inputs[0]['i']) / args.frags:.0f} "
          f"streams {args.streams}")
    print(f"  eager {eager_ms:8.1f} ms, one CUDA graph {graph_ms:8.1f} ms "
          f"({eager_ms / graph_ms:.1f}x)")
    print(f"  max diff: own sum vs forward {own_diff:.1e}, graph vs forward "
          f"{same_diff:.1e}, after moving atoms {moved_diff:.1e}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["pad", "batch", "graph"])
    parser.add_argument("models", help="directory holding <NAME>/lammps-infer.pt")
    parser.add_argument("--kinds", default="ALA",
                        help="comma-separated model names, or 'all'")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=DTYPES, default="fp32")
    parser.add_argument("--edges", choices=["cut", "all"], default="cut")
    parser.add_argument("--counts", type=int, nargs="+",
                        default=[1, 4, 16, 64], help="batch: fragments per call")
    parser.add_argument("--frags", type=int, default=1,
                        help="graph: fragments per kind")
    parser.add_argument("--streams", type=int, default=1,
                        help="graph: CUDA streams the kinds are spread over")
    args = parser.parse_args()

    # 与 client 一致：关闭 TorchScript 剖析执行器的优化
    torch._C._set_graph_executor_optimize(False)
    kinds = (sorted(os.listdir(args.models)) if args.kinds == "all"
             else args.kinds.split(","))
    dtype = DTYPES[args.precision]
    if args.mode == "pad":
        cmd_pad(args, kinds)
    elif args.mode == "batch":
        cmd_batch(args, kinds, dtype)
    else:
        cmd_graph(args, kinds, dtype)


if __name__ == "__main__":
    main()
