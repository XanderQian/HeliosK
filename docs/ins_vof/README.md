# 不可压缩 VOF 与锡滴破碎

[检查点续算和 L5–L7 预测式 AMR](predictive.md) · [分级整滴输入](../../examples/tin_predictive_3d.yaml) · [薄膜孔与液桥识别](sheet_topology.md) · [上一轮 8 µs 投影拓扑](predictive/167299/sheet_topology.png)

[薄膜和液缘 L4 预加密、夹断与卫星滴追踪](pre_refine.md) · [三维整滴输入](../../examples/tin_pre_refine_3d.yaml) · [分辨率分析](film_resolution.py) · [夹断轨迹](pinch_history.py)

[非轴对称激光、液缘模态和颈部加密](instability.md) · [4 µs 液缘提取](instability/refined/outline.png) · [模态演化](instability/refined/modes.png) · [8 µs 液丝与候选碎片统计](instability/breakup.png)

[膜厚、液缘与液丝的动态 AMR](geometry_amr.md) · [组合几何识别图](geometry/rim.png) · [激光展平](geometry/laser.png) · [液丝颈部](geometry/filament.png)

[激光驱动与加载假设](laser.md) · [7 mJ 输入](../../examples/tin_laser_3d.yaml) · [激光冲量与展平云图](laser/laser_vof.png) · [PLIC 命中对照](laser/laser_plic.png)

[PBS 实算报告与截面图](pbs_results.md) · [网格收敛检查与液缘对照](grid_study.md) · [生成和运行算例](grid_study.py) · [分析 Silo 与连通域](measure_grid.py) · [汇总与绘图](grid_figures.py)

[8 核 MPI 实现与验收](implementation.md) · [技术路线（LaTeX）](main.tex) · [参考文献源码](references.tex) · [本机 CPU 与 MPI 构建](cpu-mpi.md)

最新的[表面张力与曲率验收](implementation.md#表面张力与曲率验收)给出偏心静滴、毛细波、展平和周期液丝的对照结果，以及 Silo 与 CSV 中的曲率来源。可直接使用[偏心静滴输入](../../examples/tin_static_3d.yaml)检查寄生流。

技术路线第 1–7 节说明几何 VOF 的选型、纳秒预脉冲后液锡的物理模型和实验工况。第 8–14 节给出 PLIC、分裂输运、变系数压力投影与块 AMR 的接入方式。第 15–18 节说明内存需求、可分辨尺度及实验验收。第 19–21 节及截面图保留曲率更新前的基线。

## 单卡 CUDA 与 AMR 输出

三维 `ins_vof` 支持 CPU 多进程和单进程单 GPU，需要 HYPRE 3.2 或更高版本。默认依赖脚本安装 CPU 版 HYPRE。单卡计算时，HYPRE 和 Kokkos 都要启用 CUDA，并使用同一套 MPI。以 V100 为例，在仓库根目录执行 `CUDAARCHS=70 JOBS=2 ./scripts/build_extern_libs.sh hypre-cuda`，再按[构建指南](../guide.md#two-phase-flow)配置 `HELIOSK_DIM=3`、`HELIOSK_MODEL=ins_vof`。设置 `CUDA_VISIBLE_DEVICES` 选择一张卡后，直接运行 `heliosk examples/tin_droplet_3d.yaml`。

[压力投影](../../src/vof/pressure_projection.cpp)在重网格后重建邻接，按当前密度更新变系数泊松方程，保留粗面与四个细面之间的耦合。CPU 和 GPU 均由 [HYPRE](../../src/linear_solver/hypre_solver.cpp) 执行预条件共轭梯度迭代（PCG），预条件器为代数多重网格 BoomerAMG。投影重新计算真实残差，按 `max |dt div(u)|` 检查散度容差。压力求解不使用 CUDA Graph。

在[投影配置](../guide.md#pressure-projection-with-hypre)中可省略 `solver` 和 `preconditioner`。`solver` 接受 `hypre_pcg` 或 `pcg`，`preconditioner` 接受 `boomeramg` 或 `default`。旧输入中的 `preconditioner: mlmg` 会触发警告并使用 BoomerAMG。请删除整个 `projection.mlmg` 参数段，否则输入检查会报错。

[曲率计算](../../src/vof/curvature.hpp)先用高度函数，仅对未解出的单元拟合抛物面。相邻拟合在同一块内共享本次投影的 PLIC 切面与几何矩。[输运](../../src/vof/advection.hpp)仅对有流量的混合相供体面做 PLIC 重构。黏性项、输运和高度函数分别使用 1、2 和 4 层幽灵单元。八叉树拓扑、液层拼接和碎片连通分析仍在主机上处理。

在[锡滴算例](../../examples/tin_droplet_3d.yaml)中可用以下设置保持原输出频率。异步线程只访问已采样的主机数据。使用固定叶块尺寸的 `extract_vof_slice --cells` 时须保留逐块 Silo 输出。

```yaml
output:
  directory: tin_drop
  plot_interval: 3
  fragments: true
  format: silo
  merge_blocks: true
  asynchronous: true
```

[HDF5 和 XDMF](../guide.md#batched-hdf5-and-xdmf)需要配置 `HELIOSK_ENABLE_HDF5=ON` 并设置 `format: hdf5`。默认仍同步写逐块 Silo，检查点保持原有格式。

### 单卡 V100 实测

以下三组数据均来自接入 HYPRE 之前的版本。耗时、PCG 迭代数和加速比仅适用于当时的实现。

[周期液丝](../../examples/tin_filament_amr_3d.yaml)在一张 Tesla V100 PCIe 32 GB 上计算到 2 µs。两个版本使用相同输入，均开启合块异步 Silo 和碎片统计，每 20 步及首末帧输出，共 249 步、14 帧。计时从求解器初始化开始，包含重网格、诊断和最后一帧写完，排除 MPI 与 Kokkos 启动时间。

| 版本 | 5 次交错运行耗时（秒） | 中位数 | PCG 总迭代数 |
|---|---|---:|---:|
| 首版 CUDA 实现 `baf7edf` | 8.780、9.002、8.775、8.766、8.774 | 8.775 s | 45,190 |
| 多重网格、条件图与界面优化 | 3.716、4.354、3.720、3.745、3.716 | 3.720 s | 16,515 |

中位耗时降低 57.6%，加速 2.36 倍。两版时间步序列一致，14 帧的网格和 AMR 层级相同。首轮对照中，液相体积分数的体积加权相对 L1 差异最大为 3.85 × 10⁻⁸。优化版全程最大相对体积漂移为 1.31 × 10⁻¹³，最大 `|dt div(u)|` 为 9.96 × 10⁻¹²，低于容差 10⁻¹¹。

### MLMG 与加性多重网格对照

在一张 Tesla V100 PCIe 32 GB 上重新编译并运行两版程序。使用上面的周期液丝输入和输出设置，每版预热一次，再交错计时五次。对照版本为 `c41fc94`，新版为 `f6327e6`。输入只增加一行 `projection.preconditioner: mlmg`。两版均以 10⁻¹¹ 为散度容差，PCG 上限为 1000 次。

| 预条件器 | 五次全程耗时（秒） | 中位数 | PCG 总迭代数 |
|---|---|---:|---:|
| 加性几何多重网格 | 3.72101、3.72855、3.71830、3.72304、3.71688 | 3.72101 s | 16,515 |
| MLMG 对称 V 循环 | 3.10988、3.10219、3.09359、3.08943、3.09192 | 3.09359 s | 4,364 |

全程耗时中位数降低 16.86%，加速 1.203 倍，PCG 迭代次数减少 73.58%。五组运行的时间步序列一致。每组均核对 14 帧的网格、AMR 层级和液相体积分数，网格与层级相同，体积加权相对 L1 差异最大为 3.90 × 10⁻⁸。MLMG 的最大相对体积漂移为 7.83 × 10⁻¹⁴，最大 `|dt div(u)|` 为 9.988 × 10⁻¹²。该算例全程为 328 个叶块，重网格频繁时应另计层级构建开销。

### 首版 CUDA 输出方式对照

以下数据使用同一版 `baf7edf` 可执行文件，按上述计时范围取中位数，保留各算例原有的输出频率、碎片统计和投影容差。

| 算例 | 输出 | 重复次数 | 逐块同步 Silo | 合块异步 Silo | 合块异步 HDF5 |
|---|---|---:|---:|---:|---:|
| [锡滴](../../examples/tin_droplet_3d.yaml)，30 ns，6 步 | 每 3 步及首末帧 | 5 | 0.581 s | 0.229 s | 0.218 s |
| [周期液丝](../../examples/tin_filament_amr_3d.yaml)，2 µs，249 步 | 每 20 步及首末帧 | 3 | 11.980 s | 8.760 s | 8.764 s |

锡滴仅开启合块、同步写 Silo 用时 0.246 s。其末帧的 204 个叶块合并为 10 个矩形区域，仍有 104,448 个有效单元。三种输出的各帧按物理坐标排序后，液相体积分数、压力、曲率、三分量速度、散度和 AMR 层级逐值一致。第 3 步检查点续算与连续计算的后半段 `history.csv` 一致。

## 复核初值

在本目录运行以下命令。脚本仅依赖 Python 3 标准库，用 M09 表 I 的第一组示例计算勒让德系数与无量纲数。角宽 1.5 弧度用于示例，需结合展平速度标定。脚本不求解流场。

```bash
python3 impulse.py
python3 impulse.py --degree 64 --panels 32768
python3 impulse.py --diameter-um 39 --speed 28.9 --expansion 50.5 --width 1.5
```

## 重新生成文档

在本目录使用带有 CTeX、Fandol 字体和 TikZ 的 TeX Live，以下命令将临时文件留在根目录的 `build/` 中。

```bash
mkdir -p ../../build/ins_vof/tex
latexmk -xelatex -halt-on-error -outdir=../../build/ins_vof/tex main.tex &&
  cp ../../build/ins_vof/tex/main.pdf main.pdf
```
