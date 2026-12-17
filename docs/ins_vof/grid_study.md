# 三维锡滴与周期液丝的网格收敛检查

[2026 年 12 月 13 日 PBS 实算报告](pbs_results.md)给出各级网格的结果、时间步对照、投影轮廓阈值检查和原始数据索引。

## 可复现的计算

使用三维 `ins_vof`、Kokkos Serial 和 conda Open MPI，每进程 1 个线程。在 PBS 计算节点上构建和求解。每个算例独占一组分配的 CPU 核，全部 MPI 进程位于同一节点。不同算例可以在不同节点同时运行。每次复核使用独立目录，保留历史 8 进程试算作为对照。Python 需 NumPy、PyYAML 和 Matplotlib。

下面给出已配置好构建目录及依赖的 PBS 作业示例。作业在仓库根目录内执行，进程数由 `PBS_NODEFILE` 决定，用 `--ranks` 可以在分配范围内调小。回归按原 8 进程配置运行，分配不足时取实际核数。

```bash
cores=$(wc -l < "$PBS_NODEFILE")
cmake --build build/ins-vof --parallel "$cores"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
mpiexec -np "$((cores<8 ? cores : 8))" build/ins-vof/heliosk_tests --order decl
out=build/ins-vof/grid-repeat
python3 docs/ins_vof/grid_study.py "$out"
python3 docs/ins_vof/grid_study.py "$out" --cases sheet96sync rim128seed
python3 docs/ins_vof/measure_grid.py "$out"
python3 docs/ins_vof/measure_grid.py "$out" --cases sheet96sync rim128seed
python3 docs/ins_vof/grid_figures.py "$out/report" --collect "$out" --sections "$out" --thresholds "$out"
```

可以用 `--inputs-only` 单独生成算例，用 `--cases thread80 thread120 thread160` 等选项指定计算和分析范围。输入源为 [周期液丝](../../examples/tin_filament_3d.yaml) 和 [完整锡滴](../../examples/tin_spreading_3d.yaml)。每个目录保留原始场、`history.csv` 和 `fragments.csv`。液丝和液缘对照配置 `output.fragment_interval: 1`，逐步记录连通体，独立于 Silo 的记录间隔。省略时沿用 `plot_interval`，设置 0 时仅记录初末帧。分析脚本从 Silo 独立重建体积及几何量，写出 `checks.csv` 与 `profiles.csv`。同系列保持外域、边界、初值、物性和扰动谱相同。只有标明无扰动的对照组去掉方位扰动。

| 组名 | 空间离散 | 步长上限 | 终止时刻 |
| --- | --- | ---: | ---: |
| thread80 / 120 / 160 | 80×24²、120×36²、160×48² 均匀格，块为 10×12² | 7.5 ns | 3.60 µs |
| thread120half | 120×36² 均匀格 | 3.75 ns | 3.60 µs |
| sheet64 / 96 / 128 | 根网格 32³、48³、64³，各有一级动态 AMR，块为 8³ | 5 ns | 0.90 µs |
| sheet96half | 48³ 根网格，一级 AMR | 2.5 ns | 0.90 µs |
| sheet96sync | 同上，CFL 0.2，每四步重网格 | 2.5 ns | 0.90 µs |
| rim96quiet / rim96seed | 48³ 根网格，一级 AMR，六阶扰动分别为 0 和 1% | 5 ns | 1.50 µs |
| rim128seed | 64³ 根网格，一级 AMR，六阶扰动 1% | 5 ns | 1.50 µs |

## 判据与统计口径

- 每步检查 C 在 [0,1] 内，液相总体积相对漂移小于 10⁻¹⁰，Δt‖div u‖∞ 不超过投影容差 10⁻¹¹ 的 1.01 倍。实际步长还受 CFL、黏性和毛细限制。对中网格作步长减半检查。`sheet96half` 沿用每两步重网格，物理间隔缩短到 5 ns。`sheet96sync` 每四步重网格，保持原来的 10 ns 物理间隔和加密保护带。展平图优先选用后一组。
- 周期液丝含两个波长，半径 4 µm，初始调制 40%。从每个轴向截面的全部 C 计算等效颈径 D = 2√(Σ C Δy Δz / π)，取两段中的最小值。该量在夹断后也包括零散液体。每一步用 C ≥ 0.5 的六面连通域检查两个主体是否分离。第二大连通体内的液体体积达到初始液量 10% 且持续至少三步，记下首次满足条件的前后两个时刻。另用 5% 和 20% 检查阈值敏感性。此定义对应两个主体分离，不能定位每一处颈部先后破裂的时间。
- 整滴初始直径 67 µm，推进速度 19.7 m/s，冲量角宽 1.5 rad。对每列积分 h = Σ C Δz，在中心 16×16 µm 方窗和半径 16–24 µm 环带按实际相交面积求平均。h 是沿光轴的投影厚度。同步检查多层穿越，R95 由包围 95% 液体体积的圆柱半径定义。
- 沿 720 条等角射线双线性插值 max_z C，取从轴心出发首次降至 0.5 的半径，用线性插值求交点。记录从核心退出后再次进入液体的射线数。液缘模态幅值为半径离散傅里叶系数绝对值的两倍，单位 µm。液量矩 m4、m6 则是 |∫C(x+iy)ᵐdV| / ∫CrᵐdV，用来独立检查方位各向异性。两种量均不能直接解释为丝数。
- `--thresholds` 从三组整滴原始场重取 0.25、0.50、0.75 三个投影轮廓，并与已记录的 0.50 结果交叉核对。三维连通性仍用 C ≥ 0.5。`gap_*` 记录首次在每个波长内各找到一个低于阈值的完整截面时的 Silo 帧时刻。该量受存帧间隔限制，逐步分离判据只用 `fragments.csv`。
- 按技术路线第 17、18 节，膜厚 6 格、丝径 10 格、统计滴径 8 格是分辨率筛查值。空间差异以较细网格为分母，时间差异以半步结果为分母。比较相邻细网格的半径差 3% 和夹断时刻差 10%，同时检查变化是否随加密缩小。早期半径只代表该时刻，不能替代最大展平半径。单次差值小、液量守恒或两滴体积相近均不足以说明破碎收敛。
