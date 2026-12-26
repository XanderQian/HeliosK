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

三维 `ins_vof` 支持 CPU 多进程和单进程单 GPU。使用已启用 CUDA 的 Kokkos 和配套的编译器，按[构建指南](../guide.md)配置 `HELIOSK_DIM=3`、`HELIOSK_MODEL=ins_vof`。设置 `CUDA_VISIBLE_DEVICES` 选择一张卡后，直接运行 `heliosk examples/tin_droplet_3d.yaml`。

[压力投影](../../src/vof/pressure_projection.cpp)在重网格后重建六面邻接，跨级压力梯度使用粗面与四个细面的面积平均。CPU 保留块内对称 Gauss–Seidel 预条件，GPU 使用 Jacobi 预条件，复用迭代向量，每次 PCG 迭代只回传一次归约结果。两种后端均重新计算真实残差，检验 `max |dt div(u)|`。八叉树拓扑、液层拼接和碎片连通分析仍在主机上处理。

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

在 Tesla V100 PCIe 32 GB 上用同一 CUDA 可执行文件对比输出方式。计时从求解器初始化开始，包含重网格、诊断和最后一帧写完，排除 MPI 与 Kokkos 启动时间。每行均取中位数，使用原算例的输出频率、碎片统计和投影容差。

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
