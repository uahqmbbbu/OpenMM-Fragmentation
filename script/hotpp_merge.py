#!/usr/bin/env python
"""把 21 类 HotPP 蛋白片段模型合成一个网络，导出给 client-protein-merged。

每类模型（models_by_HotPP/<名称>/lammps-infer.pt）含 base、delta 两个结构相同的
MiaoNet，21 类共 42 个。合并后每个参数叠成 [42, ...]，原子与边按所属网络分组、
补齐到 tile 行，通道线性层按 tile 取权重做 bmm；全部片段一次算完。

  export  逐项检查 21 个原模型结构一致，合成后导出 TorchScript 文件；文件中另记
          各类的截断半径、支持的元素与原模型文件的 SHA-1，client 启动时核对
  check   载入导出的文件，用随机片段与原模型逐片段比较能量与力（默认 CPU、fp64）

  python script/hotpp_merge.py export /path/to/models_by_HotPP --merged hotpp-merged.pt
  python script/hotpp_merge.py check  /path/to/models_by_HotPP --merged hotpp-merged.pt

导出的网络提供两个方法，client 依次调用：
  prepare_plan(片段类别, 片段原子数, 片段边数上限, 每块边数上限, tile, 'kind')
      在 CPU 上把片段按类别排列、切块，返回每块的布局；
  energy_forces(坐标, 元素, 原子类别, idx_i, idx_j, 布局, 片段序号, 片段数)
      返回各片段能量、各原子的力（eV、eV/Å）。
每块的边按 chunk（同类的一段连续片段，最多 64 个）排列，每个 chunk 恰好给出
布局中的 cap 条边：截断内的原子对在前，空位用截断外的原子对补齐，其贡献为 0。
合成的权重（径向 MLP、张量积后的通道线性层）用 fp64 保存；fp64 计算时必须重新载入
文件再转精度。
"""
import argparse
import hashlib
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['ACE-NME', 'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY',
         'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP',
         'TYR', 'VAL']
DTYPES = {'fp32': torch.float32, 'fp64': torch.float64}
# 各 block 张量积的 (输入阶, 径向阶, 输出阶)；TiledBlock.aggregate 按此次序逐项写出
COMB = [[(0, 0, 0), (0, 1, 1), (0, 2, 2)],
        [(0, 0, 0), (0, 1, 1), (0, 2, 2), (1, 0, 1), (1, 1, 0), (1, 1, 2),
         (1, 2, 1), (2, 0, 2), (2, 1, 1), (2, 2, 0), (2, 2, 2)]]
COMBINATIONS = [COMB[0], COMB[1], COMB[1], COMB[1],
                [(0, 0, 0), (1, 1, 0), (2, 2, 0)]]


def children(module):
    return list(module.children())


def kind_cutoff(originals, kind):
    """建边用的截断半径：原模型顶层的 cutoff，与基础版、LAMMPS 相同。"""
    return float(originals[kind].cutoff)


def check_cutoffs(name, model):
    """网络内部各处的截断半径必须与顶层 cutoff 相同。

    基础版和 LAMMPS 按顶层 cutoff 建边；内部截断半径更大时，两者之间的原子对
    在原模型中不算、在合并网络中却有贡献，结果会不同，因此拒绝导出。
    """
    top = float(model.cutoff)
    if not top > 0:
        raise ValueError(f'{name}: cutoff 必须为正')
    for label in ('base', 'delta'):
        for path, m in getattr(model.models, label).named_modules():
            if path.endswith('cutoff_fn') and float(m.cutoff) != top:
                raise ValueError(f'{name}/{label}.{path}: 截断半径 {float(m.cutoff)} Å 与模型的 cutoff '
                                 f'{top} Å 不同，合并网络不支持')


def stack_attr(modules, name):
    return torch.stack([getattr(m, name).detach().clone().float() for m in modules])


# ------------------------------ 合并网络 ------------------------------

class TiledLinear(nn.Module):
    """42 组线性层叠成 [G, out, in]；输入每 tile 行属于同一组，按 tile 取权重做 bmm。"""
    __constants__ = ['has_bias']
    def __init__(self, weight, bias, has_bias):
        super().__init__()
        self.has_bias = has_bias
        self.register_buffer('weight', weight)
        self.register_buffer('bias', bias)

    def forward(self, x: Tensor, groups: Tensor) -> Tensor:
        w = self.weight.index_select(0, groups)
        t = x.transpose(1, -1).contiguous()
        shape = list(t.shape)
        shape[-1] = w.size(1)
        y = torch.bmm(t.reshape(groups.numel(), -1, w.size(2)), w.transpose(1, 2))
        if self.has_bias:
            y = y + self.bias.index_select(0, groups).unsqueeze(1)
        return y.reshape(shape).transpose(1, -1)


def stacked_linear(modules):
    """把各网络同一位置的 nn.Linear 叠起来；无 bias 时补零占位。"""
    weight = stack_attr(modules, 'weight')
    has_bias = modules[0].bias is not None
    bias = (stack_attr(modules, 'bias') if has_bias
            else torch.zeros(len(modules), weight.size(1)))
    return TiledLinear(weight, bias, has_bias)


class NativeScatter(nn.Module):
    def forward(self, value: Tensor, index: Tensor, n_atoms: int) -> Tensor:
        shape = list(value.shape)
        shape[0] = n_atoms
        # expand 是零步长视图，反向只保存索引，不保存完整的 value
        index_shape = [index.size(0)] + [1] * (value.dim() - 1)
        expanded = index.reshape(index_shape).expand_as(value)
        return torch.zeros(shape, device=value.device, dtype=value.dtype).scatter_add_(0, expanded, value)


class Gate(nn.Module):
    def __init__(self, modules, way):
        super().__init__()
        self.way = way
        self.register_buffer('weight', stack_attr(modules, 'weights'))
        self.register_buffer('bias', stack_attr(modules, 'bias'))

    def forward(self, x: Tensor, atom_group: Tensor) -> Tensor:
        if self.way == 0:
            return F.silu(x)
        norm = (self.weight[atom_group] * x.reshape(x.size(0), x.size(1), -1)
                .pow(2).sum(2) + self.bias[atom_group])
        factor = norm.sigmoid()
        for _ in range(self.way):
            factor = factor.unsqueeze(-1)
        return factor * x


def polynomial(d: Tensor, cutoff: Tensor, p: Tensor) -> Tensor:
    x = d / cutoff
    out = (-(p + 1) * (p + 2) / 2 * x.pow(p) + 1.
           + p * (p + 2) * x.pow(p + 1) - p * (p + 1) / 2 * x.pow(p + 2))
    # 原模型把布尔掩码先转为 fp32，再参与乘法。
    return out * (x < 1).to(torch.float32)


class TiledBlock(nn.Module):
    """一层 MiaoNet；modules 为 42 个网络同一层的 node_block。"""
    __constants__ = ['stage']
    def __init__(self, modules, index):
        super().__init__()
        conv = [m.graph_conv for m in modules]
        radial = [m.radial_fn for m in conv]
        self.register_buffer('freqs', stack_attr([m.radial_fn for m in radial], 'freqs'))
        self.register_buffer('cutoff', stack_attr([m.cutoff_fn for m in radial], 'cutoff'))
        self.register_buffer('p', stack_attr([m.cutoff_fn for m in radial], 'p'))
        self.r1 = stacked_linear([getattr(m.mlp, '0') for m in radial])
        # 径向 MLP 第二层与其后的三个 rbf_mixing 线性层预先相乘，合成一层。原始
        # 权重是 fp32，乘积需要多于 24 位有效数字，合成的权重用 fp64 保存。
        r2 = stacked_linear([getattr(m.mlp, '2') for m in radial])
        mix = [stacked_linear([getattr(m.rbf_mixing_list, str(k)).linear.linear for m in conv])
               for k in range(3)]
        fused_w = torch.cat([torch.bmm(m.weight.double(), r2.weight.double()) for m in mix], dim=1)
        fused_b = torch.cat([torch.bmm(m.weight.double(), r2.bias.double().unsqueeze(-1))
                             .squeeze(-1) for m in mix], dim=1)
        self.fused = TiledLinear(fused_w, fused_b, True)
        self.u = nn.ModuleList([stacked_linear([getattr(m.U.linear_list, str(k)) for m in conv])
                                for k in range(1 if index == 0 else 3)])
        self.stage = 0 if index == 0 else (2 if index == 4 else 1)  # 首层、中间层、末层
        self.product_way: List[int] = [c for _, _, c in COMBINATIONS[index]]
        ways = 1 if index == 4 else 3
        # 输出阶相同的各项张量积原先各过一个通道线性层，相加、除以 norm_factor 后再过
        # self_interact；这些都是线性运算，预先乘成每阶一层，输入为各项按通道拼接。
        # 与径向权重相同，乘积用 fp64 保存。
        norm = stack_attr(modules, 'norm_factor').double().view(-1, 1, 1)
        products = [stacked_linear([getattr(m.tensor_product.linear_list, str(k)).linear for m in conv])
                    for k in range(len(self.product_way))]
        mixed = []
        for way in range(ways):
            si = stacked_linear([getattr(m.self_interact.linear_list, str(way)) for m in modules])
            weight = torch.cat([torch.bmm(si.weight.double(), m.weight.double())
                                for m, c in zip(products, self.product_way) if c == way], dim=2)
            mixed.append(TiledLinear(weight / norm, si.bias.double(), True))
        self.mixed = nn.ModuleList(mixed)
        self.scatter = NativeScatter()
        self.gates = nn.ModuleList([
            Gate([getattr(m.non_linear.activate_list, str(k)) for m in modules], k)
            for k in range(ways)])

    def aggregate(self, x: Dict[int, Tensor], f0: Tensor, f1: Tensor, f2: Tensor,
                  moments: List[Tensor], i: Tensor, n_atoms: int) -> List[Tensor]:
        """各项张量积按中心原子求和，次序同 COMBINATIONS。

        边的 b 阶张量为 f_b u^b（u 为边的单位向量），各项因此可以共用 x1·u、x2·u 与
        u·x2·u，不必逐项展开再缩并。每步的时间主要花在读写边上的张量，共用后读写量
        少约 1/4。每项算出后立即散射到原子，不留边上的结果。
        """
        u, x0 = moments[1].unsqueeze(1), x[0]
        out = [self.scatter(x0 * f0, i, n_atoms)]                                               # 0 0 0
        if self.stage < 2:
            out.append(self.scatter((x0 * f1).unsqueeze(-1) * u, i, n_atoms))                   # 0 1 1
            out.append(self.scatter((x0 * f2).unsqueeze(-1).unsqueeze(-1)
                                    * moments[2].unsqueeze(1), i, n_atoms))                     # 0 2 2
        if self.stage > 0:
            x1, x2, uu = x[1], x[2], u.unsqueeze(2)
            x1u = (x1 * u).sum(-1)
            x2u = (x2 * uu).sum(-1)
            ux2u = (x2u * u).sum(-1)
            if self.stage == 1:
                out.append(self.scatter(x1 * f0.unsqueeze(-1), i, n_atoms))                     # 1 0 1
                out.append(self.scatter(x1u * f1, i, n_atoms))                                  # 1 1 0
                out.append(self.scatter((x1 * f1.unsqueeze(-1)).unsqueeze(-1) * uu, i, n_atoms))    # 1 1 2
                out.append(self.scatter((x1u * f2).unsqueeze(-1) * u, i, n_atoms))              # 1 2 1
                out.append(self.scatter(x2 * f0.unsqueeze(-1).unsqueeze(-1), i, n_atoms))       # 2 0 2
                out.append(self.scatter(x2u * f1.unsqueeze(-1), i, n_atoms))                    # 2 1 1
                out.append(self.scatter(ux2u * f2, i, n_atoms))                                 # 2 2 0
                out.append(self.scatter((x2u * f2.unsqueeze(-1)).unsqueeze(-1) * uu, i, n_atoms))   # 2 2 2
            else:
                out.append(self.scatter(x1u * f1, i, n_atoms))                                  # 1 1 0
                out.append(self.scatter(ux2u * f2, i, n_atoms))                                 # 2 2 0
        return out

    def forward(self, node: Dict[int, Tensor], d: Tensor, moments: List[Tensor],
                i: Tensor, j: Tensor, layout: Dict[str, Tensor]) -> Dict[int, Tensor]:
        ag, eg = layout['ag'], layout['eg']
        a_groups, e_groups = layout['a_groups'], layout['e_groups']
        dist, freq = d.unsqueeze(1), self.freqs[eg]
        rbf = (dist * freq).sin() / (torch.where(dist == 0, 1., dist) * freq)
        hidden = F.silu(self.r1(rbf, e_groups))
        cut = (polynomial(d, self.cutoff[eg], self.p[eg]) * layout['valid']).unsqueeze(1)
        radial = torch.split(self.fused(hidden, e_groups) * cut, 64, dim=1)
        x = torch.jit.annotate(Dict[int, Tensor], {})
        for way, linear in enumerate(self.u):
            x[way] = linear(node[way], a_groups)[j]
        products = self.aggregate(x, radial[0], radial[1], radial[2], moments, i, ag.numel())
        result = torch.jit.annotate(Dict[int, Tensor], {})
        for way, linear in enumerate(self.mixed):
            parts = torch.jit.annotate(List[Tensor], [])
            for k, c in enumerate(self.product_way):
                if c == way:
                    parts.append(products[k])
            result[way] = linear(torch.cat(parts, dim=1), a_groups)
        for way, gate in enumerate(self.gates):
            result[way] = gate(result[way], ag)
        for way in result:
            if way in node:
                result[way] = node[way] + result[way]
        return result


@torch.jit.script
def tiled_layout_cpu(kind: Tensor, edge_kind: Tensor, tile_size: int) -> Tuple[Dict[str, Tensor], List[int], List[int]]:
    """一块的 tile 布局（CPU）：组号 g = 2*类别 + (0=base, 1=delta)，每组补齐到 tile 行。"""
    if tile_size < 1 or kind.device.type != 'cpu' or edge_kind.device.type != 'cpu':
        raise ValueError('layout preparation requires CPU tensors and T>0')
    local = torch.zeros_like(kind)
    out_base, out_delta = torch.zeros_like(kind), torch.zeros_like(kind)
    data = torch.jit.annotate(Dict[str, List[int]], {})
    for name in ['groups', 'a_groups', 'e_groups', 'ag', 'eg', 'atom_map', 'edge_map', 'valid', 'ei_offset']:
        data[name] = torch.jit.annotate(List[int], [])
    ac = torch.jit.annotate(List[int], [])
    ec = torch.jit.annotate(List[int], [])
    offset = 0
    for k in range(21):
        a = (kind == k).nonzero().flatten()
        if a.numel() == 0:
            continue
        e = (edge_kind == k).nonzero().flatten()
        if e.numel() == 0:
            raise ValueError('active kind has no edge slots')
        local[a] = torch.arange(a.numel())
        ai = torch.jit.annotate(List[int], a.tolist())
        ei = torch.jit.annotate(List[int], e.tolist())
        na = ((a.numel() + tile_size - 1) // tile_size) * tile_size
        ne = ((e.numel() + tile_size - 1) // tile_size) * tile_size
        for side in range(2):
            g = 2 * k + side
            ac.append(na)
            ec.append(ne)
            data['groups'].append(g)
            data['a_groups'].extend([g] * (na // tile_size))
            data['e_groups'].extend([g] * (ne // tile_size))
            data['ag'].extend([g] * na)
            data['eg'].extend([g] * ne)
            data['atom_map'].extend(ai + [0] * (na - a.numel()))
            data['edge_map'].extend(ei + [0] * (ne - e.numel()))
            data['valid'].extend([1] * e.numel() + [0] * (ne - e.numel()))
            data['ei_offset'].extend([offset] * ne)
            if side == 0:
                out_base[a] = offset + torch.arange(a.numel())
            else:
                out_delta[a] = offset + torch.arange(a.numel())
            offset += na
    result = torch.jit.annotate(Dict[str, Tensor], {})
    for name, values in data.items():
        result[name] = torch.tensor(values, dtype=torch.long)
    result['local'], result['out_base'], result['out_delta'] = local, out_base, out_delta
    return result, ac, ec


class LeanMerged(nn.Module):
    """导出的合并网络：21 类 × (base, delta)，加上每类的 GroundEnergy 表。"""
    def __init__(self, originals):
        super().__init__()
        nets = [getattr(m.models, s) for m in originals for s in ('base', 'delta')]
        self.register_buffer('embedding', stack_attr([m.embedding_layer.z_weights for m in nets], 'weight'))
        self.register_buffer('mean', stack_attr(nets, 'mean'))
        self.register_buffer('std', stack_attr(nets, 'std'))
        # 用 fp64 做 one-hot @ 表，再转回 fp32；当前 one-hot 权重不损失精度。
        ground = [m.models.ground_energy for m in originals]
        self.register_buffer('ground', torch.stack([
            (m.embedding_layer.z_weights.weight.double() @ m.ground_energy.double()).float()
            for m in ground]))
        self.blocks = nn.ModuleList([TiledBlock([
            getattr(m.en_equivalent_blocks, str(k)).node_block for m in nets], k)
            for k in range(5)])
        reads = [m.readout_layer.layer_dict.site_energy for m in nets]
        self.read1 = stacked_linear([m.layer1.linear for m in reads])
        self.read2 = stacked_linear([m.layer2.linear for m in reads])

    def forward(self, coordinate: Tensor, species: Tensor, kind: Tensor,
                idx_i: Tensor, idx_j: Tensor, layout: Dict[str, Tensor]) -> Tensor:
        d, moments, i, j = self.geometry(coordinate, idx_i, idx_j, layout)
        node = self.initial(species, layout)
        for block in self.blocks:
            node = block(node, d, moments, i, j, layout)
        return self.readout(node[0], species, kind, layout)

    @torch.jit.export
    def geometry(self, coordinate: Tensor, idx_i: Tensor, idx_j: Tensor,
                 layout: Dict[str, Tensor]) -> Tuple[Tensor, List[Tensor], Tensor, Tensor]:
        # edge_map 引用每步输入的边位置，ei/ej 是组内原子位置；两者不能混用。
        edge = layout['edge_map']
        rij = coordinate[idx_j[edge]] - coordinate[idx_i[edge]]
        # 不写 safe[:, 0] = 1.：TorchScript 会先在 CPU 上建标量张量再拷到 GPU，
        # 录制 CUDA Graph 时不允许
        safe = torch.zeros_like(rij)
        safe.select(1, 0).fill_(1.)
        rij = torch.where(layout['valid'].unsqueeze(1).to(torch.bool), rij, safe)
        d = rij.norm(p=2, dim=-1)
        u = rij / d.unsqueeze(1)
        moments = [torch.ones_like(d), u, u.unsqueeze(-1) * u.unsqueeze(-2)]
        i = layout['ei_offset'] + torch.where(layout['valid'].to(torch.bool), layout['local'][idx_i[edge]], 0)
        j = layout['ei_offset'] + torch.where(layout['valid'].to(torch.bool), layout['local'][idx_j[edge]], 0)
        return d, moments, i, j

    @torch.jit.export
    def initial(self, species: Tensor, layout: Dict[str, Tensor]) -> Dict[int, Tensor]:
        return {0: self.embedding[layout['ag'], species[layout['atom_map']]]}

    @torch.jit.export
    def block_forward(self, index: int, node: Dict[int, Tensor], d: Tensor,
                      moments: List[Tensor], i: Tensor, j: Tensor,
                      layout: Dict[str, Tensor]) -> Dict[int, Tensor]:
        result = node
        for k, block in enumerate(self.blocks):
            if k == index:
                result = block(node, d, moments, i, j, layout)
        return result

    @torch.jit.export
    def readout(self, feature: Tensor, species: Tensor, kind: Tensor,
                layout: Dict[str, Tensor]) -> Tensor:
        value = self.read2(F.silu(self.read1(feature, layout['a_groups'])), layout['a_groups']).squeeze(1)
        value = value * self.std[layout['ag']] + self.mean[layout['ag']]
        return self.ground[kind, species] + value[layout['out_base']] + value[layout['out_delta']]

    @torch.jit.export
    def energy_forces(self, coordinate: Tensor, species: Tensor, kind: Tensor,
                      idx_i: Tensor, idx_j: Tensor, layout: Dict[str, Tensor],
                      batch: Tensor, n_fragments: int, recompute: bool = False) -> Tuple[Tensor, Tensor, Tensor]:
        """recompute=True 时逐 block 重算反向，显存约减半、耗时多约 1/3。"""
        pos = coordinate.detach().requires_grad_(True)
        if not recompute:
            site = self.forward(pos, species, kind, idx_i, idx_j, layout)
            gradients = torch.autograd.grad([site.sum()], [pos])
            force_grad = gradients[0]
            assert force_grad is not None
        else:
            d, moments, i, j = self.geometry(pos, idx_i, idx_j, layout)
            geom = [d.detach().requires_grad_(True), moments[1].detach().requires_grad_(True),
                    moments[2].detach().requires_grad_(True)]
            bm = [moments[0].detach(), geom[1], geom[2]]
            states = torch.jit.annotate(List[Dict[int, Tensor]], [])
            with torch.no_grad():
                node = self.initial(species, layout)
                for k in range(5):
                    states.append(node)
                    node = self.block_forward(k, node, geom[0], bm, i, j, layout)
            feature = node[0].detach().requires_grad_(True)
            site = self.readout(feature, species, kind, layout)
            read_grad = torch.autograd.grad([site.sum()], [feature])[0]
            assert read_grad is not None
            adjoint = {0: read_grad}
            accumulated = [torch.zeros_like(g) for g in geom]
            for reverse in range(5):
                k = 4 - reverse
                keys = sorted(states[k].keys())
                inputs = torch.jit.annotate(Dict[int, Tensor], {})
                features = torch.jit.annotate(List[Tensor], [])
                for way in keys:
                    inputs[way] = states[k][way].detach().requires_grad_(k > 0)
                    if k > 0:
                        features.append(inputs[way])
                output = self.block_forward(k, inputs, geom[0], bm, i, j, layout)
                outputs = torch.jit.annotate(List[Tensor], [])
                vjp = torch.jit.annotate(List[Optional[Tensor]], [])
                for way in sorted(output.keys()):
                    outputs.append(output[way])
                    vjp.append(adjoint[way])
                # 末层只有标量输出，用不到二阶几何量，其梯度为 None
                gradients = torch.autograd.grad(outputs, features + geom, grad_outputs=vjp, allow_unused=True)
                for g in range(3):
                    value = gradients[len(features) + g]
                    if value is not None:
                        accumulated[g].add_(value)
                adjoint = torch.jit.annotate(Dict[int, Tensor], {})
                if k > 0:
                    for n, way in enumerate(keys):
                        value = gradients[n]
                        assert value is not None
                        adjoint[way] = value
            vjp_geom = torch.jit.annotate(List[Optional[Tensor]], [])
            for value in accumulated:
                vjp_geom.append(value)
            force_grad = torch.autograd.grad([d, moments[1], moments[2]], [pos], grad_outputs=vjp_geom)[0]
            assert force_grad is not None
        energy = site.new_zeros([n_fragments]).index_add(0, batch, site)
        return energy.detach(), -force_grad.detach(), site.detach()

    @torch.jit.export
    def prepare_plan(self, fragment_kind: Tensor, fragment_atoms: Tensor, fragment_edge_caps: Tensor,
                     max_edges: int = 0, tile_size: int = 16, partition: str = 'kind') -> List[Dict[str, Tensor]]:
        """CPU 上切块：片段按类别排列，每块的边数上限之和不超过 max_edges（0 为一块）。

        每块的布局另含 _ 开头的键：块内原子在输入中的序号、片段序号、各 chunk 的
        边数（chunk 内各片段上限之和）、片段数与类别等，供 client 建边与回填结果。
        """
        if fragment_kind.device.type != 'cpu' or fragment_atoms.device.type != 'cpu' or fragment_edge_caps.device.type != 'cpu':
            raise ValueError('prepare_plan requires CPU int64 tensors')
        if fragment_kind.dtype != torch.long or fragment_atoms.dtype != torch.long or fragment_edge_caps.dtype != torch.long:
            raise ValueError('prepare_plan requires int64')
        n = fragment_kind.numel()
        if fragment_kind.dim() != 1 or fragment_atoms.dim() != 1 or fragment_edge_caps.dim() != 1 or n == 0 or fragment_atoms.numel() != n or fragment_edge_caps.numel() != n:
            raise ValueError('fragment metadata must be equally sized nonempty vectors')
        if max_edges < 0 or tile_size < 1 or (partition != 'kind' and partition != 'order'):
            raise ValueError('invalid budget/T/partition')
        kinds = torch.jit.annotate(List[int], fragment_kind.tolist())
        atoms = torch.jit.annotate(List[int], fragment_atoms.tolist())
        caps = torch.jit.annotate(List[int], fragment_edge_caps.tolist())
        global_order = torch.jit.annotate(List[int], torch.argsort(fragment_kind, stable=True).tolist())
        number = [0] * n
        global_atom = [0] * n
        input_atom = [0] * n
        total = 0
        for f in range(n):
            if kinds[f] < 0 or kinds[f] >= 21 or atoms[f] < 2 or caps[f] < 1 or caps[f] > atoms[f] * (atoms[f] - 1):
                raise ValueError('invalid kind/atom count/edge cap')
            if max_edges > 0 and caps[f] > max_edges:
                raise ValueError('one whole fragment exceeds edge budget')
            input_atom[f] = total
            total += atoms[f]
        total = 0
        for index, f in enumerate(global_order):
            number[f], global_atom[f] = index, total
            total += atoms[f]
        order = global_order if partition == 'kind' else list(range(n))
        selections = torch.jit.annotate(List[List[int]], [])
        selected = torch.jit.annotate(List[int], [])
        used = 0
        for f in order:
            if max_edges > 0 and len(selected) > 0 and used + caps[f] > max_edges:
                selections.append(selected)
                selected = torch.jit.annotate(List[int], [])
                used = 0
            selected.append(f)
            used += caps[f]
        if len(selected) > 0:
            selections.append(selected)
        result = torch.jit.annotate(List[Dict[str, Tensor]], [])
        for selection in selections:
            ordered = torch.jit.annotate(List[int], [])
            for f in global_order:
                if f in selection:
                    ordered.append(f)
            ak = torch.jit.annotate(List[int], [])
            ek = torch.jit.annotate(List[int], [])
            amap = torch.jit.annotate(List[int], [])
            imap = torch.jit.annotate(List[int], [])
            batch = torch.jit.annotate(List[int], [])
            fragmap = torch.jit.annotate(List[int], [])
            local_atoms = torch.jit.annotate(List[int], [])
            chunk_caps = torch.jit.annotate(List[int], [])
            chunk_frags = torch.jit.annotate(List[int], [])
            chunk_kinds = torch.jit.annotate(List[int], [])
            for local_f, f in enumerate(ordered):
                ak.extend([kinds[f]] * atoms[f])
                ek.extend([kinds[f]] * caps[f])
                amap.extend(list(range(global_atom[f], global_atom[f] + atoms[f])))
                imap.extend(list(range(input_atom[f], input_atom[f] + atoms[f])))
                batch.extend([local_f] * atoms[f])
                fragmap.append(number[f])
                local_atoms.append(atoms[f])
                # chunk 为同类的一段连续片段，最多 64 个
                if len(chunk_caps) == 0 or chunk_kinds[-1] != kinds[f] or chunk_frags[-1] == 64:
                    chunk_caps.append(caps[f])
                    chunk_frags.append(1)
                    chunk_kinds.append(kinds[f])
                else:
                    chunk_caps[-1] += caps[f]
                    chunk_frags[-1] += 1
            layout, ac, ec = tiled_layout_cpu(torch.tensor(ak, dtype=torch.long), torch.tensor(ek, dtype=torch.long), tile_size)
            layout['_atom_counts'] = torch.tensor(ac, dtype=torch.long)
            layout['_edge_counts'] = torch.tensor(ec, dtype=torch.long)
            layout['_atom_global'] = torch.tensor(amap, dtype=torch.long)
            layout['_atom_input'] = torch.tensor(imap, dtype=torch.long)
            layout['_frag_global'] = torch.tensor(fragmap, dtype=torch.long)
            layout['_fragment_ids'] = torch.tensor(ordered, dtype=torch.long)
            layout['_fragment_atoms'] = torch.tensor(local_atoms, dtype=torch.long)
            layout['_batch'] = torch.tensor(batch, dtype=torch.long)
            layout['_kind'] = torch.tensor(ak, dtype=torch.long)
            layout['_chunk_caps'] = torch.tensor(chunk_caps, dtype=torch.long)
            layout['_chunk_fragments'] = torch.tensor(chunk_frags, dtype=torch.long)
            layout['_chunk_kinds'] = torch.tensor(chunk_kinds, dtype=torch.long)
            result.append(layout)
        return result


# ------------------------------ 原模型检查 ------------------------------

def canonical(code):
    return re.sub(r'\.___torch_mangle_\d+', '', code)


def fingerprint(net):
    """连同未执行的初始边嵌入一并检查，拒绝静默接受不同架构。"""
    result = {}
    for name, m in net.named_modules():
        attrs = {}
        for a in ('conv_mode', 'max_in_way', 'max_r_way', 'combinations',
                  'n_channel', 'n_hidden', 'n_max', 'r_max', 'target_way'):
            if hasattr(m, a):
                attrs[a] = getattr(m, a)
        result[name] = {'attrs': attrs, 'code': canonical(m.code) if hasattr(m, 'code') else ''}
    result['shapes'] = {n: list(p.shape) for n, p in net.state_dict().items()}
    return result


def validate_supported(net, label):
    """检查首模型也属于当前实现支持的架构，不能只与首模型互相比对。"""
    def linear(m, out_dim, in_dim, bias):
        if (tuple(m.weight.shape) != (out_dim, in_dim)
                or (m.bias is not None) != bias
                or (bias and tuple(m.bias.shape) != (out_dim,))):
            raise ValueError(f'{label}: 不支持的 Linear 形状/bias')

    def radial(m):
        layers = children(m.mlp)
        if len(layers) != 3 or layers[1].original_name != 'SiLU':
            raise ValueError(f'{label}: 径向 MLP 必须为 Linear/SiLU/Linear')
        linear(layers[0], 64, 8, False)
        linear(layers[2], 64, 64, True)
        if (tuple(m.radial_fn.freqs.shape) != (8,)
                or not torch.all(m.radial_fn.freqs != 0)):
            raise ValueError(f'{label}: 非法 Bessel 频率')
        for v in (m.cutoff_fn.cutoff, m.cutoff_fn.p):
            if v.numel() != 1:
                raise ValueError(f'{label}: cutoff/p 必须是标量')
        if not (float(m.cutoff_fn.cutoff) > 0 and float(m.cutoff_fn.p) >= 1):
            raise ValueError(f'{label}: 非法 cutoff/p')

    radial(net.radial_fn)
    for k, block in enumerate(children(net.en_equivalent_blocks)):
        n, c = block.node_block, block.node_block.graph_conv
        radial(c.radial_fn)
        if n.norm_factor.numel() != 1 or float(n.norm_factor) <= 0:
            raise ValueError(f'{label}/{k}: norm_factor 必须为正标量')
        for layers, ways in ((c.U.linear_list, 1 if k == 0 else 3),
                             (n.self_interact.linear_list, 1 if k == 4 else 3)):
            if len(children(layers)) != ways:
                raise ValueError(f'{label}/{k}: 高阶线性层数量不一致')
            for way, m in enumerate(children(layers)):
                linear(m, 64, 64, way == 0)
        if len(children(c.rbf_mixing_list)) != 3:
            raise ValueError(f'{label}/{k}: 需要 3 个 rbf_mixing')
        for m in children(c.rbf_mixing_list):
            linear(m.linear.linear, 64, 64, False)
        if len(children(c.tensor_product.linear_list)) != len(COMBINATIONS[k]):
            raise ValueError(f'{label}/{k}: TensorProduct 线性层数量不一致')
        for m in children(c.tensor_product.linear_list):
            linear(m.linear, 64, 64, False)
        gates = children(n.non_linear.activate_list)
        if len(gates) != (1 if k == 4 else 3):
            raise ValueError(f'{label}/{k}: TensorSilu 数量不一致')
        for m in gates:
            if m.weights.shape != (64,) or m.bias.shape != (64,):
                raise ValueError(f'{label}/{k}: TensorSilu 参数形状不一致')
    r = net.readout_layer.layer_dict.site_energy
    linear(r.layer1.linear, 64, 64, True)
    linear(r.layer2.linear, 1, 64, True)
    if net.mean.numel() != 1 or net.std.numel() != 1:
        raise ValueError(f'{label}: mean/std 必须为标量')


def model_paths(directory):
    return [Path(directory) / name / 'lammps-infer.pt' for name in NAMES]


def load_originals(directory):
    """载入 21 个原模型，逐项检查结构与合并实现一致。"""
    enum = (ROOT / 'src/fragment/protein_residues.h').read_text()
    found = re.findall(r'V\((\w+)\)', enum.split('enum class Amino')[0])
    if [n.replace('_', '-') for n in found] != NAMES:
        raise ValueError('Amino 枚举顺序变化，请更新脚本')
    paths = model_paths(directory)
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('全部 21 类必须齐全，缺少：' + ', '.join(missing))
    models = [torch.jit.load(str(p), map_location='cpu').eval() for p in paths]
    reference = fingerprint(models[0].models.base)
    top = canonical(models[0].calculate.code)
    for name, model in zip(NAMES, models):
        if canonical(model.calculate.code) != top:
            raise ValueError(f'{name}: MultiAtomicModule.calculate 不一致')
        if model.target_way != {'site_energy': 0}:
            raise ValueError(f'{name}: 不支持的输出')
        if not torch.isfinite(model.models.ground_energy.ground_energy).all():
            raise ValueError(f'{name}: 非有限 ground_energy')
        ge = model.models.ground_energy
        expected = torch.eye(5)[:, :5 if name in ('CYS', 'MET') else 4]
        if not torch.equal(ge.embedding_layer.z_weights.weight, expected):
            raise ValueError(f'{name}: GroundEnergy 需要 one-hot [5,4/5]')
        check_cutoffs(name, model)
        for label in ('base', 'delta'):
            net = getattr(model.models, label)
            if fingerprint(net) != reference:
                raise ValueError(f'{name}/{label}: 源码、属性或参数形状不同')
            if len(children(net.en_equivalent_blocks)) != 5 or net.embedding_layer.z_weights.weight.shape != (5, 64):
                raise ValueError(f'{name}/{label}: 只支持 5 block / 64 channel')
            for k, block in enumerate(children(net.en_equivalent_blocks)):
                conv = block.node_block.graph_conv
                if (conv.conv_mode != 'node_j' or conv.max_in_way != (0 if k == 0 else 2)
                        or conv.max_r_way != 2 or conv.tensor_product.combinations != COMBINATIONS[k]
                        or block.edge_block is not None):
                    raise ValueError(f'{name}/{label}/{k}: 不支持的卷积结构')
                # cutoff/p 可以跨组不同，但每组内部必须合法；不取首模型常数代替。
                for cut in (conv.cutoff_fn, conv.radial_fn.cutoff_fn):
                    if not (float(cut.cutoff) > 0 and float(cut.p) >= 1):
                        raise ValueError(f'{name}/{label}/{k}: 非法 cutoff/p')
                freq = conv.radial_fn.radial_fn.freqs
                if freq.shape != (8,) or not torch.all(freq != 0):
                    raise ValueError(f'{name}/{label}/{k}: 非法频率')
            validate_supported(net, f'{name}/{label}')
            if not all(torch.isfinite(p).all() for p in net.state_dict().values()):
                raise ValueError(f'{name}/{label}: 权重含非有限数')
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return models


# ------------------------------ export ------------------------------

def inspect_capture_graph(graph):
    """找出录制 CUDA Graph 时不允许的操作（同步、隐含的 CPU 张量与拷贝）。

    只是静态审查，不能代替实际录图；client 录图失败时会改为每步直接计算。
    """
    # optimize(False) 会让 inline pass 保留部分 CallMethod，不能把未展开当成审查通过。
    # 仅在静态展开时临时打开，退出后恢复调用方的执行器选项。
    with torch.jit.optimized_execution(True):
        graph = graph.copy()
        torch._C._jit_pass_inline(graph)
    problems = []
    forbidden = {'aten::item', 'aten::_local_scalar_dense', 'aten::nonzero',
                 'aten::tensor', 'aten::as_tensor', 'aten::new_tensor', 'aten::scalar_tensor',
                 'prim::NumToTensor', 'prim::PythonOp', 'prim::Print', 'aten::is_nonzero',
                 'aten::cpu', 'aten::cuda', 'aten::tolist', 'aten::numpy',
                 'aten::index_put', 'aten::index_put_', 'prim::CallMethod', 'prim::CallFunction'}
    factories = ('aten::zeros', 'aten::ones', 'aten::empty', 'aten::empty_strided',
                 'aten::full', 'aten::arange', 'aten::eye', 'aten::rand', 'aten::randn',
                 'aten::randint', 'aten::linspace', 'aten::logspace')

    def walk(block):
        for node in block.nodes():
            kind = node.kind()
            tensor_input = any(isinstance(v.type(), torch._C.TensorType) for v in node.inputs())
            if kind in forbidden or (kind in ('aten::Int', 'aten::Bool') and tensor_input):
                problems.append(str(node))
            # 只改 dtype 的转换保留设备，其余拷贝或转换都要单独审阅
            if kind in ('aten::copy_', 'aten::to', 'aten::_to_copy', 'aten::type_as'):
                if kind != 'aten::to' or not str(node.schema()).startswith('aten::to.dtype('):
                    problems.append(str(node))
            # 新建张量的设备必须取自输入张量
            if kind in factories:
                schema = torch._C.parse_schema(node.schema())
                device_pos = next((i for i, arg in enumerate(schema.arguments) if arg.name == 'device'), None)
                origin = list(node.inputs())[device_pos].node().kind() if device_pos is not None else 'missing'
                if origin != 'prim::device':
                    problems.append('device not taken from an input: ' + str(node))
            for child in node.blocks():
                walk(child)
    walk(graph)
    return problems


def export(args):
    models = load_originals(args.models)
    module = LeanMerged(models).eval()
    # 供 C++ client 读取：截断半径用于建边，元素表用于检查输入，校验和用于确认
    # 合并文件由同一套原模型导出
    module.kind_names = list(NAMES)
    module.kind_cutoff = [kind_cutoff(models, k) for k in range(21)]
    module.kind_elements = [[int(z) for z in m.all_elements.flatten().tolist()] for m in models]
    module.source_sha1 = [hashlib.sha1(p.read_bytes()).hexdigest() for p in model_paths(args.models)]
    merged = torch.jit.script(module)
    for name in ('forward', 'geometry', 'initial', 'block_forward', 'readout', 'energy_forces'):
        problems = inspect_capture_graph(getattr(merged, name).graph)
        if problems:
            raise ValueError(f'{name} 含录图时不允许的操作：\n' + '\n'.join(problems))
    path = Path(args.merged)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(merged, str(path))
    print(f'已导出 {path}（{path.stat().st_size / 2**20:.1f} MiB）：21 类 / 42 组原权重 fp32，'
          '合成的权重 fp64')


# ------------------------------ check ------------------------------

def synthetic(kind, count, box, generator):
    """边长 box Å 的立方体内随机放 count 个原子，间距不小于 1 Å。"""
    points = []
    while len(points) < count:
        p = torch.rand(3, generator=generator, dtype=torch.float64) * box
        if all((p - q).norm() > 1 for q in points):
            points.append(p)
    species = torch.tensor(([0, 1, 0, 1, 2, 0, 3] * count)[:count])  # H C H C N H O ...
    if NAMES[kind] in ('CYS', 'MET'):
        species[-1] = 4  # S
    return torch.stack(points), species


def ordered_pairs(n):
    i, j = torch.meshgrid(torch.arange(n), torch.arange(n), indexing='ij')
    off = i != j
    return i[off], j[off]


def edge_cap(within, n):
    """与 client 相同：截断内的边数加 10%（至少 16 条），不超过全部有序原子对。"""
    return min(within + max(math.ceil(0.1 * within), 16), n * (n - 1))


def reference(model, pos, species, cutoff):
    """原模型 forward，边为截断内的全部有序原子对。"""
    i, j = ordered_pairs(len(species))
    keep = (pos[j] - pos[i]).square().sum(1) < cutoff ** 2
    pos = pos.detach().requires_grad_(True)
    data = {'coordinate': pos, 'atomic_number': species, 'idx_i': i[keep], 'idx_j': j[keep],
            'ghost_neigh': j[keep], 'batch': torch.zeros_like(species)}
    out = model(data, ['energy', 'forces', 'site_energy'], False)
    return out['energy_p'].detach()[0], out['forces_p'].detach()


def merged_forward(model, frags, cutoffs, max_edges, tile_size):
    """按 client 的做法：定边数上限、prepare_plan 切块，每个 chunk 截断内的边在前、截断外补齐。"""
    pos = torch.cat([p for _, p, _ in frags])
    species = torch.cat([z for _, _, z in frags])
    kinds, atoms, caps = [], [], []
    for k, p, z in frags:
        i, j = ordered_pairs(len(z))
        within = int(((p[j] - p[i]).square().sum(1) < cutoffs[k] ** 2).sum())
        kinds.append(k)
        atoms.append(len(z))
        caps.append(edge_cap(within, len(z)))
    plan = model.prepare_plan(torch.tensor(kinds), torch.tensor(atoms), torch.tensor(caps),
                              max_edges, tile_size, 'kind')
    energy = torch.zeros(len(frags), dtype=pos.dtype)
    forces = torch.zeros_like(pos)
    padded = 0
    for layout in plan:
        coordinate = pos[layout['_atom_input']]
        fragment_atoms = layout['_fragment_atoms'].tolist()
        ii, jj = [], []
        begin, frag = 0, 0
        for cap, count, k in zip(layout['_chunk_caps'].tolist(), layout['_chunk_fragments'].tolist(),
                                 layout['_chunk_kinds'].tolist()):
            pi, pj = [], []
            for n in fragment_atoms[frag:frag + count]:
                i, j = ordered_pairs(n)
                pi.append(i + begin)
                pj.append(j + begin)
                begin += n
            frag += count
            pi, pj = torch.cat(pi), torch.cat(pj)
            within = (coordinate[pj] - coordinate[pi]).square().sum(1) < cutoffs[k] ** 2
            order = torch.argsort((~within).to(torch.uint8), stable=True)[:cap]
            padded += cap - int(within.sum())
            ii.append(pi[order])
            jj.append(pj[order])
        e, f, _ = model.energy_forces(coordinate, species[layout['_atom_input']], layout['_kind'],
                                      torch.cat(ii), torch.cat(jj), layout, layout['_batch'],
                                      len(layout['_fragment_ids']), False)
        energy[layout['_fragment_ids']] = e
        forces[layout['_atom_input']] = f
    return energy, forces, len(plan), padded


def check(args):
    dtype = DTYPES[args.precision]
    models = load_originals(args.models)
    cutoffs = [kind_cutoff(models, k) for k in range(21)]
    # 合成的权重是 fp64：先按 fp64 载入再转精度，不能从已降为 fp32 的网络转回
    merged = torch.jit.load(str(args.merged), map_location='cpu').eval().to(dtype)
    stale = [name for name, p, h in zip(NAMES, model_paths(args.models), merged.source_sha1)
             if hashlib.sha1(p.read_bytes()).hexdigest() != h]
    if stale:
        raise SystemExit(f'{args.merged} 不是由这套原模型导出的（{", ".join(stale)} 不同），请重新导出')
    models = [m.to(dtype=dtype) for m in models]

    # 每类两个片段，原子数各类不同；输入顺序打乱，检查 prepare_plan 的排序与切块
    generator = torch.Generator().manual_seed(args.seed)
    frags = []
    for _ in range(2):
        for k in range(21):
            pos, species = synthetic(k, args.atoms + k % 3, args.box, generator)
            frags.append((k, pos.to(dtype), species))
    frags = frags[::2] + frags[1::2]
    ref = [reference(models[k], p, z, cutoffs[k]) for k, p, z in frags]
    ref_energy = torch.stack([e for e, _ in ref])
    ref_forces = torch.cat([f for _, f in ref])

    limit_e, limit_f = (1e-9, 1e-10) if dtype == torch.float64 else (1e-2, 1e-4)
    failed = False
    total = sum(edge_cap(int(((p[j] - p[i]).square().sum(1) < cutoffs[k] ** 2).sum()), len(z))
                for k, p, z in frags for i, j in [ordered_pairs(len(z))])
    for max_edges in (0, total // 4):
        energy, forces, blocks, padded = merged_forward(merged, frags, cutoffs, max_edges, args.tile)
        de = float((energy - ref_energy).abs().max())
        df = float((forces - ref_forces).abs().max())
        ok = de <= limit_e and df <= limit_f
        failed |= not ok
        print(f'[{"PASS" if ok else "FAIL"}] {len(frags)} 个片段，{blocks} 块，补齐 {padded} 条截断外的边：'
              f'能量最大差 {de:.2e} eV（限 {limit_e:g}），力最大差 {df:.2e} eV/Å（限 {limit_f:g}）')
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ('export', 'check'):
        p = subs.add_parser(name)
        p.add_argument('models', help='含 21 个 <名称>/lammps-infer.pt 的目录（models_by_HotPP），必须齐全')
        p.add_argument('--merged', required=True, help='合并文件路径')
    p = subs.choices['check']
    p.add_argument('--precision', choices=DTYPES, default='fp64')
    p.add_argument('--atoms', type=int, default=14, help='随机片段的原子数（各类另加 0～2 个），默认 14')
    p.add_argument('--box', type=float, default=8.0, help='随机片段所在立方体的边长（Å），默认 8')
    p.add_argument('--tile', type=int, default=16, help='tile 行数，默认 16')
    p.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    if args.command == 'check' and (args.atoms < 7 or args.tile < 1):
        parser.error('--atoms 至少 7（覆盖全部元素），--tile 至少 1')
    # 与 client 相同，关闭 TorchScript 的图优化
    torch._C._set_graph_executor_optimize(False)
    if args.command == 'export':
        export(args)
    else:
        check(args)


if __name__ == '__main__':
    main()
