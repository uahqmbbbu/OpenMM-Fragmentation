# 蛋白片段 HotPP 推理加速：两种融合方案

状态：固定上限补齐与方案 1 已在 client-protein-torch 中实现（2026-12-08，
实现与实测见 3.5 节）；方案 2 尚未实现。数据测于 2026-12-08，RTX 2050
（4 GB），模型为 models_by_HotPP（RPA/cc-pVDZ delta-learning）。

## 1 现状

### 1.1 推理流程（client-protein-torch / ProteinInferencer）

以下是方案 1 之前的逐次调用路径，现保留为 CPU 设备、--no-cuda-graph 与录图
失败时的路径。

- 每种残基一个模型，共 21 个（ACE-NME 与 20 种氨基酸），只加载体系中出现的类别。
- 片段按类别分组，同类片段每 batch 个组成一个 chunk，每个 chunk 每步调用一次
  模型。
- 每次调用依次做：
  1. 拷入坐标；
  2. 在 GPU 上算片段内距离，用 nonzero 取 4 Å 内的原子对作为边（边数随构象
     变化，nonzero 还会让 GPU 与 CPU 同步一次）；
  3. TorchScript 解释执行模型，autograd 求力；
  4. 拷回能量和力。
- 片段大小 12 原子（ACE-NME）到 36 原子（ARG、TRP），同类片段原子数相同。

### 1.2 模型结构

- 每个 lammps-infer.pt = GroundEnergy + base（MiaoNet）+ delta（MiaoNet），
  三者的原子能量相加。
- MiaoNet：5 层，64 通道，笛卡尔张量阶 0–2，8 个径向基，截断 4 Å。
  单个 MiaoNet 36.7 万参数，整个模型 73.4 万，权重为 fp32。
- 21 个模型的结构与代码完全相同，只有 CYS、MET 的元素嵌入多一种元素 S
  （多 5 个参数）。
- 21 个模型的 base、delta 权重两两不同：base 不是共享的，不能只算一次。

### 1.3 耗时构成（RTX 2050，fp32）

单个模型（ALA，22 原子的合成片段，约 226 条边）随 batch 的耗时：

| 每次调用的片段数 | 每次调用 | 每片段 |
|---:|---:|---:|
| 1 | 61 ms | 61 ms |
| 4 | 83 ms | 21 ms |
| 16 | 247 ms | 15.4 ms |
| 64 | 929 ms | 14.5 ms |

- 每次调用约有 45 ms 固定开销：约 2950 次 CUDA kernel 启动加上 TorchScript
  解释器的开销，都在 CPU 一侧。
- 在此之上每片段约 15 ms；batch 到 16 左右 GPU 就跑满了。
- 测试肽（test/protein-infer，17 残基，33 片段，18 类）fp32 每步约 1.4 s，
  按每次 45 ms 估算，其中约六成是 18 次调用的固定开销。
- 小蛋白（Chignolin、Trp-cage）中多数残基类型只出现 1–3 次，固定开销占大头。
  这部分开销在 CPU 一侧，换更快的 GPU 也不会消失。

## 2 共同前提：固定形状的边

两种方案都要求每次调用的张量形状固定。原子数和片段组成在 MD 中本来就不变，
只有边数随构象变化，需要固定下来。

### 2.1 截断外的边贡献为零

HotPP 的截断函数在 r ≥ rc 处值与导数都为 0，所以把截断外的原子对也作为边传入，
能量和力不变。已在新模型的 ACE-NME、ALA、TRP、CYS 上验证（fp64，22 原子片段，
截断内的 214–288 条边与全部 462 个原子对比较）：能量差 0，力差在 1e-14 eV/Å
以下（script/hotpp_speedup.py pad）。

### 2.2 不直接用全部原子对

全部原子对形状固定，但边数约翻倍（22 原子片段：226 → 462）。在 2050 上，
录成一张图后的 GPU 时间也随之翻倍（309 → 600 ms），因此不采用。

### 2.3 固定上限补齐

- **上限**：Prepare 时用初始构型实测每个 chunk 的截断内边数，乘以
  （1 + 余量）作为该 chunk 的边数上限 E_cap。
- **每步建边**（全部在 GPU 上，都是固定形状的运算，不再调用 nonzero）：
  1. 算片段内的距离矩阵，标记截断内的原子对；
  2. 稳定排序，把截断内的原子对排到前面；
  3. 取前 E_cap 条，空余位置自然由截断外的原子对补满，它们贡献为 0。
- **溢出**：把截断内的实际边数和能量一起拷回 CPU（这一步本来就要同步）。若超过
  E_cap，加大上限、重建该 chunk（方案 1 中还要重新录图），并重算本步。
- **数值差异**：边的排列顺序与现在不同，求和顺序随之改变，结果只在舍入误差
  量级上有差异。

实现时的调整（3.5 节）：

- client 的 Prepare 时还没有坐标（第一次请求才带来坐标），上限改在首次
  Forward 时按当时的构型实测，随后录图。
- 余量取 10% 与 16 条中较大者，且不超过片段内全部有序原子对数。
- 稳定排序后截断内的边与 nonzero 给出的顺序完全相同，补齐的边接在后面。

## 3 方案 1：把全部调用录进一张 CUDA Graph

### 3.1 做法

- **分批**：保留现有分批，即同类片段每 batch 个一批。
- **绕开模型自带的 forward**：forward 里按片段求和的 _scatter_add 没有给
  dim_size，会用 max().item() 取片段数，引起同步，录图时直接报错。改为：
  1. 调用模型的 calculate，取每个原子的能量 site_energy；
  2. 自己按片段 index_add 求片段能量；
  3. 对 site_energy 的总和用 autograd 求坐标梯度，取负即为力。

  这与 forward 内部的做法相同。
- **Prepare 时**：
  1. 为全部 chunk 分配静态的输入、输出张量；
  2. 在另一条 stream 上预热几次；
  3. 用一张 at::cuda::CUDAGraph 录下全部 chunk 的"建边 + 模型 + 求力"。不同
     类别可分到几条 stream 上并行。
- **每步**：
  1. 把坐标拷进静态张量；
  2. replay；
  3. 拷出能量、力和边数，检查是否溢出。
- **回退**：CPU 设备，或录图失败时，退回现在的逐次调用路径。

### 3.2 原型实测

Python 原型，RTX 2050，fp32。21 类模型，22 原子合成片段，只取截断内的边。

| 情形 | 现在逐个调用 | 一张图 |
|---|---:|---:|
| 每类 1 片段 | 约 1.4 s | 0.31 s |
| 每类 3 片段 | 1.4–2.2 s | 0.92 s |
| 每类 1 片段，全部原子对 | 约 1.4 s | 0.68 s（单 stream）／0.60 s（4 条或 21 条 stream） |
| fp64，4 类，每类 1 片段 | 744 ms | 683 ms |

- 笔记本 GPU 上逐个调用的耗时波动较大，表中给出观测到的范围。
- **精度**：与原模型 forward 相比，同一组边、同一坐标下 fp64 差 5e-15，
  fp32 差 1e-6–3e-3 eV（求和顺序不同带来的 fp32 舍入）。改变坐标后 replay，
  结果与直接调用的差异在同一量级，说明图确实读取了新坐标。
- **吃满 batch 的好处**：录图后每类 1 片段时每片段 14.7 ms，每类 3 片段时
  14.5 ms，已经与单模型大 batch 的饱和值（14.5–15.4 ms）持平。
- **fp64**：2050 的 fp64 算力很弱，GPU 计算占绝对主导，录图几乎不提速。

### 3.3 优点与局限

- 改动只在 client，模型文件不动，类型内的 batch 照旧。
- 去掉了 CPU 一侧的全部固定开销，也去掉了每步的 nonzero 同步。
- GPU 上的 kernel 数没有减少，每个 chunk 仍约 2950 个。只出现一次的残基依然是
  很小的 kernel：在 2050 上这不是瓶颈，在大卡上可能成为瓶颈（见第 4 节）。

### 3.4 风险及实测结论

- libtorch C++ 中录制 TorchScript 前向加 autograd 反向：已实测可行（3.5 节）。
- 图的内存池常驻显存：测试肽上比逐次调用多 0.4–0.6 GB（3.5 节），大体系的
  占用仍需在目标体系上确认。
- calculate 路径在当前 21 个模型上没有同步操作，录图成功；合作方更新模型后
  若出现同步操作，录图会失败，client 自动退回逐次调用并在 stderr 说明原因。
  test/protein-infer/run.sh 在 CUDA 上检查各例确实录图成功、溢出后确实
  重新录图，回退会使测试失败，不会被数值一致掩盖。

### 3.5 C++ 实现与实测

实现在 src/infer/protein_inferencer.cpp：

- CUDA 设备上默认走 CUDA Graph 路径；--no-cuda-graph、CPU 设备、编译时没找到
  CUDA runtime 头文件、录图失败时走 1.1 节的逐次调用路径。
- 全部 chunk 的坐标与结果各打包成一个张量，每步一次拷入、一次 replay、一次
  拷出（截断内的边数另拷一次，与结果同步）。
- 录图：在一条非默认 stream 上预热 2 次，再用一张 at::cuda::CUDAGraph 录下
  全部 chunk；单条 stream，未做多 stream 并行（2050 上收益约 10%，3.2 节）。
  录完释放预热留在缓存中的显存。
- 溢出：某批截断内的边数超过上限时，client 输出一行提示，把该批上限扩大为
  新边数加余量，重新预热、录图，并重算本步。
- 录图失败：PyTorch 2.5 的 capture_end 在 cudaStreamEndCapture 报错时直接
  抛出，跳过了三项收尾：
  - 结束 allocator 的录制状态，allocator 因此一直处于“录制中”，不再把缓存的
    显存还给驱动；
  - 释放图的私有内存池；
  - 恢复注册到本图的随机数生成器（至少有默认的 CUDA 生成器）的录制标志，
    否则之后在录制之外调用 torch.rand 等会报错。
  client 在回退前补做这三项并清空缓存。
- 编译：CUDAGraph.h 需要完整的 CUDA runtime 头文件，不链接 cudart。CMake 对
  各候选目录（含 CMAKE_INCLUDE_PATH、CMAKE_PREFIX_PATH 中的每一项）实际编译一次
  CUDAGraph.h，取第一个通过的（pip 的 nvidia-cuda-runtime 包缺 crt/ 下的
  头文件，单独用它通不过）；都不通过时只编逐次调用路径。

测试肽（test/protein-infer，17 残基，33 片段，18 类，截断内 7874 条边，上限
合计 8669 条）每步耗时，取第 2–4 次请求的平均：

| 精度 | batch | 旧 client | --no-cuda-graph | CUDA Graph | 首次请求（含录图） |
|---|---:|---:|---:|---:|---:|
| fp32 | 64 | 1.14 s | 1.13 s | 0.61 s | 4.0 s |
| fp32 | 1 | 1.98 s | 2.04 s | 0.68 s | 6.8 s |
| fp64 | 64 | 3.32 s | 3.31 s | 3.25 s | 11.7 s |
| fp64 | 1 | 3.90 s | 3.79 s | 3.43 s | 13.3 s |

- test/protein-sp 的 MD（fp32，batch 64）每步 1.16 s → 0.61 s。
- **饱和程度**：CUDA Graph 路径 fp32 每条边约 70 µs（0.61 s / 8669 条），
  单模型大 batch 的饱和值约 64 µs（ALA，batch 64：14.7 ms/片段，约 230 条
  边），Python 原型的一张图约 72 µs。2050 上已接近饱和，剩余时间几乎都是
  GPU 计算；补齐的 10% 边也按同样比例计入耗时。
- **fp64**：GPU 计算占绝对主导，提速很小，与 3.2 节一致。
- **首次请求**：预热两次加录图，约为 3.5 次逐次调用的耗时；溢出后重新录图的
  代价相同。
- **显存**（nvidia-smi，整卡占用，空闲时约 150 MiB）：

  | 情形 | 逐次调用 | CUDA Graph 稳态 | CUDA Graph 峰值 |
  |---|---:|---:|---:|
  | fp32，batch 64 | 522 MiB | 930 MiB | 1120 MiB |
  | fp32，batch 1 | 406 MiB | 1100 MiB | 1184 MiB |
  | fp64，batch 64 | 752 MiB | 1212 MiB | 1604 MiB |

**一致性**（test/protein-infer/run.sh，cuda:0）：

- fp64 下 CUDA Graph 路径与逐次调用路径（batch 1）的能量相同，力差
  6e-12 kJ/mol/nm；batch 5 分批时同样。
- 把构型向质心压缩到 0.9 倍后，17 个 chunk 的边数超过上限，重新录图后结果与
  逐次调用差 1e-11 kJ/mol/nm；再回到原构型，结果与首次相同。
- 有限差分（ACE、GLY、PRO、NME 的 99 个坐标）在 CUDA Graph 路径上通过，
  最大误差 5.6e-4 kJ/mol/nm（最大力 2.4e3）。
- test/protein-sp 单点：新旧 client 的 ModMLP 能量在 1e-10 Eh 内相同，
  力差 2e-16 Eh/Å。
- 录图失败的回退：临时在录制末尾加一次同步（.item()）使录图失败，client 在
  stderr 给出原因后改走逐次调用，结果与参考相同。回退后的稳态显存与只走逐次
  调用相差 40–60 MiB；补做清理之前多出约 450 MiB（fp32，batch 64）与
  330 MiB（fp64，batch 1）。这一检查要改代码，没有留在测试脚本中。
- 用到 CUDA 随机数的模型：把各模型包一层，calculate 中调用 torch.rand 并
  .item() 一次，使录图失败。补做生成器清理之前，回退后的第一次 forward 就
  报 "Offset increment outside graph capture encountered unexpectedly"；之后
  回退正常，结果与参考相同（含压缩构型的重算）。这一检查要临时的模型，同样
  没有留在测试脚本中。

## 4 方案 2：把权重合成一个网络

### 4.1 做法

- 21 类 × （base、delta）= 42 个同构的 MiaoNet。把每个参数叠成
  [42, …]：元素嵌入统一补到 5 种元素（不含 S 的类别补零行）。
- 一次前向处理全部片段，每个原子和每条边带上所属网络的序号：
  - 通道线性层（64×64）改为分组矩阵乘。原子按类别连续排列，可用补齐后的
    bmm 或 grouped GEMM；
  - 逐通道的非线性、径向 MLP、张量积的混合权重同样按组取参数；
  - base 与 delta 作为同一批里的两组网络，也可以拼成 128 通道。
- 片段能量 = GroundEnergy + base + delta，按片段求和，力仍由 autograd 求得。
- **实现**：照模型里导出的 TorchScript 代码（或开源的 hotpp）在 PyTorch 中重写
  MiaoNet 前向，再写一个脚本把 21 个模型合并导出成一个 TorchScript 文件给
  client。逐类验证与原模型的能量和力一致到 fp64 舍入级。
- 可与方案 1 叠加：融合后的网络同样录成一张图。

### 4.2 收益

- 每步 kernel 数从约 2950 × chunk 数降到约 2950。
- 全部片段一个 batch，跨类别也能吃到 batch 的好处。

### 4.3 局限与成本

- 在 2050 上预计没有收益：方案 1 之后每片段耗时已经达到饱和值（3.2 节）。只有
  在需要更大 batch 才能跑满的卡上（4090、A100 等）才有空间。
- 重写和验证的工作量大。合作方每次发布新模型（如即将到来的 cc-pVQZ 模型）都要
  重新合并，好在可以脚本化。
- 依赖 HotPP 的内部结构，合作方改动网络结构时要跟进。
- 分组矩阵乘的效率低于普通矩阵乘。

## 5 建议顺序

1. ~~实现固定上限补齐和方案 1，用 test/protein-infer、test/protein-sp 验证：
   能量、力与现有路径一致，分批无关，有限差分通过。~~ 已完成（3.5 节）。
2. 在实际使用的 GPU 和精度下测两组数：
   - 单模型每片段耗时随 batch 的变化，得到饱和值（script/hotpp_speedup.py
     batch）；
   - 方案 1 之后整步的每片段耗时（test/protein-infer/run.sh 输出的每次请求
     耗时，或 client 在 MD 中的每步耗时）。

   2050 fp32 上两者已基本相同（3.5 节）。
3. 若两者差距明显（小 kernel 成为瓶颈），再做方案 2。

待定：目标 GPU 和精度尚未确定。2050 的 fp64 数据没有参考价值；若生产要用 fp64，
需在 fp64 算力强的卡（如 A100）上测。

## 附：测量方法

- **合成片段**：在 6 Å 的立方体内随机放 22 个原子，原子间距不小于 1 Å，
  截断内约 200–290 条边；元素按固定模式填充。只用于计时，不代表真实构型的能量。
- **原型脚本**：script/hotpp_speedup.py，MODELS 为 models_by_HotPP 目录：
  - `pad`：补齐截断外原子对前后的能量与力对比（2.1 节）；
  - `batch`：单个模型的耗时随每次调用片段数的变化（1.3 节）；
  - `graph`：多类模型录成一张 CUDA Graph，与逐个调用比较耗时与结果（3.2 节）。

  ```bash
  python script/hotpp_speedup.py pad   $MODELS --kinds ACE-NME,ALA,TRP,CYS
  python script/hotpp_speedup.py batch $MODELS --kinds ALA --counts 1 4 16 64
  python script/hotpp_speedup.py graph $MODELS --kinds all --frags 1 --streams 4 --edges cut
  ```
