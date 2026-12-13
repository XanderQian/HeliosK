# 激光锡滴的展平、液缘模态与碎片统计

**可用的液缘信号来自 2 µm 复算的 2.73–4.00 µs。** 4 µs 时液缘平均半径为 100.77 µm，外轮廓平均半径为 106.10 µm。此时主液片仍连通，局部凸起未达到径向液丝判据。4 µm 长时计算在 8 µs 出现大量阈值敏感的碎片。当前结果只支持报告形态和候选统计，尚不能给出锡滴实际夹断时刻、液丝根数或卫星滴粒径谱。

## 三维形态与厚度

![2 µm 复算的三维界面](instability/refined/shape.png)

[2 µm 膜厚云图](instability/refined/thickness.png) · [4 µm 长时三维形态](instability/shape.png) · [4 µm 长时膜厚云图](instability/thickness.png)

三维图在 AMR 叶单元中心组成的对偶网格上以四面体提取 $C=0.5$ 等值面，同组各帧保持视角和比例尺。薄膜完全可能在这个等值面上消失，同时仍有液量。膜厚图直接沿 $z$ 积分 $H=\sum C_i\Delta z_i$，多层重叠时相加。每次读取几何记录都核对 $\sum H_j A_j$ 与三维液量。图中的位置在质心平移参考系中。

## 液缘提取与模态

![4 µs 时液缘位置与外轮廓对照](instability/refined/outline.png)

[下载 2 µm 复算的逐角度半径记录](instability/refined/rim_profile.csv) · [下载 4、6、8、10 阶幅值](instability/refined/modes_selected.csv)

[提取程序](rim_instability.py)读取 `geometry.csv`。将投影方格按面积保守细分到同一格距，以 $H>0.05\Delta$ 选湿区，$\Delta$ 取该投影位置的实际粗侧网格尺寸。取四连通液量最大的区域，在其液量质心向外发出 384 条等角射线。分开记录两种半径。

- **外轮廓** `front` 是射线离开主液片投影方格并集的最远交点。它会跟随突起和液丝尖端，可能跨过内孔。
- **隆起液缘** `ridge` 从外侧厚度峰提取。要求峰位半径至少为外轮廓中位半径的 60%，峰高至少跨一格，距外边缘不超过 1.6 倍局部尺度，向内一倍局部尺度处仍连接到厚度不超过峰高 85% 的液片。排除多层重叠区、已标记的液丝和颈部。采样步距为投影细格宽的一半。

对每个有效轮廓，以 $R-\overline R=\sum_m(a_m\cos m\theta+b_m\sin m\theta)$ 定义幅值 $A_m=\sqrt{a_m^2+b_m^2}$。输出 1–16 阶的正余弦系数、绝对和相对幅值。覆盖率至少 90% 且最长缺段不超过 6 个角点时才允许周期线性插值，否则整帧该轮廓的谱记为 NaN。相邻两帧都满足每波至少 6 格、幅值大于 $0.05\Delta$ 时才输出 $[\ln A_m(t_i)-\ln A_m(t_{i-1})]/(t_i-t_{i-1})$，单位为每秒。这是离散增长率，无法凭它单独确定失稳机制。

![2 µm 复算的外轮廓与液缘周向幅值](instability/refined/modes.png)

| 液缘模态 | 首个有效帧 2.727 µs，µm | 4.000 µs，µm |
| --- | ---: | ---: |
| 4 | 1.134 | 1.195 |
| 6，光斑调制阶数 | 0.678 | 0.924 |
| 8 | 0.510 | 0.929 |
| 10，压力冲量调制阶数 | 0.293 | 0.221 |

13 帧有效液缘数据中，6 阶有起伏，10 阶由峰值 0.335 µm 回落。4、8 阶与笛卡尔网格对称性相容，幅值与指定扰动相当或更高。液缘采样步距为 1 µm，表中小数用于复核谱运算，不代表界面定位精度。2 µm 组没有同分辨率的无扰动对照，不能把模态变化唯一归因于激光。见[完整频谱](instability/refined/rim_modes.csv)、[几何历史](instability/refined/rim_history.csv)和[长时扰动与对照](instability/modes.png)。

## 激光输入与计算条件

使用[完整三维输入](../../examples/tin_instability_3d.yaml)。直径 67 µm，7 mJ、10 ns 高斯脉冲，1.064 µm 波长。采用球面首次命中、吸收率 0.30 与[经验反冲压力](laser.md)，在初始时刻施加压力冲量，球谐最高阶 16。计算域从 256 × 256 × 192 µm 扩至 768 × 768 × 256 µm。为控制 CPU 计算成本，外相密度从原激光示例的 0.7 调至 7 kg/m³，液相 7000 kg/m³，密度比 1000。动力黏度为 1.8 和 0.018 mPa·s，表面张力为 0.54 N/m。扰动、外相和反冲系数均属探索参数，未按实验标定。

```yaml
# 下列两行分别放在 laser.beams 的单个光束内和 ablation 内
azimuthal_modes: [{m: 6, amplitude: 0.02, phase: 0.35}]
impulse_modes: [{m: 10, amplitude: 0.01, phase: 0.65}]
```

两处均使用 $1+\sum_m A_m\cos(m\phi-\delta_m)$。相位为弧度，阶数从 1 至 `droplet.degree`，每组振幅绝对值之和不大于 1。光斑需要非零靶面半轴，每束光线数至少为最高调制阶数的两倍加一。[光束](../../src/laser/beam.cpp)按物理靶面方位调制后，整束重新归一化。[冲量](../../src/laser/pressure_impulse.hpp)在时间积分后独立调制并保持球面标量积分。两种归一化不保证相同的吸收能量或矢量冲量。`ablation.impulse_axis` 默认为首束光传播方向，也可给出非零三分量向量。基准方位为实验室 x 轴在法平面的投影，单位轴的 x 分量绝对值达到 0.8 时改用 y 轴，第二基向量按右手规则生成。去掉两组调制得到对照，其他激光参数保持不变。

[扰动组能量记录](instability/driven/laser_balance.csv)显示吸收 0.32962 mJ，平移速度的 z 分量为 20.265 m/s。用等面积表面单元对载荷做方位积分，入射能量的 6 阶相对幅值为 1.975%，压力冲量的 10 阶为 0.999%，球谐投影后两者在冲量中的相对幅值分别为 1.713% 和 0.643%。输入振幅与表面最终载荷需要分开解释。

## 液丝数量与候选卫星滴

![8 µs 扰动与对照的液丝计数和候选粒径分布](instability/breakup.png)

液丝计数从主液片上半径超过外轮廓中位数 60% 的液丝和颈部标签中提取八连通核心。核心沿径向的长度须同时达到 3 格、横向宽度的 1.5 倍和核心中位厚度。三组完整锡滴所有记录帧均为 **0 根满足条件的径向液丝**。这项计数有方向和分辨率限制，短凸起、弯折和脱离的结构可能不计入。独立的[合成双液丝测试](../../test/vof/test_rim_instability.py)覆盖正确计数的情况。

碎片取三维 AMR 叶单元中 $C\geq 0.5$ 的面连通分量，去掉液量最大的母体，再排除小于 8 个单元的分量。逐帧按所选单元的 $V=\sum C_i V_i$ 计算等效直径 $D=(6V/\pi)^{1/3}$，不累计跨帧个数。8 µs 扰动组的 66 个候选体直径为 8.53–13.63 µm，中位数 10.22 µm，仅约 2.6 个网格宽度。对照组有 61 个候选体，中位数为 10.88 µm。两组都缺少可追踪的液丝夹断前史。

[独立的三维连通性复核](fragment_sensitivity.py)从 Silo 文件重建粗细网格面邻接，在共同采样步核对 $C\geq 0.5$ 分量总数。下表的液量占比包含母体与小分量，分母是无阈值的全部液量。候选数始终要求至少 8 格。

| 时刻与组别 | $C\geq0.1$ 候选数 | $C\geq0.3$ 候选数 | $C\geq0.5$ 候选数 | $C\geq0.5$ 液量占比 |
| --- | ---: | ---: | ---: | ---: |
| [3.916 µs 扰动，4 µm](instability/driven/sensitivity.csv) | 0 | 1 | 4 | 71.98% |
| [4.000 µs 扰动，2 µm](instability/refined/sensitivity.csv) | 0 | 0 | 0 | 88.29% |
| [8.000 µs 扰动，4 µm](instability/driven/sensitivity.csv) | 29 | 54 | 66 | 44.03% |
| [8.000 µs 对照，4 µm](instability/control/sensitivity.csv) | 22 | 46 | 61 | 43.27% |

前两行只作邻近时刻的分辨率对照。4 µm 扰动组在 3.916 µs 时，主液片投影面积中厚度不足两格的比例已达 100%，8 µs 时为 99.93%。2 µm 组在 4 µs 时为 47.16%。粗网格可将一片相连的薄液层切成多个孤立的高体积分数区域，足以严重影响计数。后续应在颈部出现前就提高膜和液缘分辨率，并在相同细网格上做无扰动与单模态对照。

[扰动组计数](instability/driven/satellite_history.csv) · [逐个候选体](instability/driven/satellites.csv) · [对照组计数](instability/control/satellite_history.csv) · [液丝及分辨率记录](instability/driven/rim_history.csv)

## 颈部加密

[几何判定](../../src/vof/sheet_geometry.hpp)检查液丝横向极大、沿轴向局部极小和两侧连续的肩部。两侧厚度至少比局部高 15%，腰部自身至少跨 2 格，才允许发出颈部请求。[重网格](../../src/vof/refinement.hpp)保护整个截面，周期方向可跨缝。见[几何控制项](geometry_amr.md)。

完整锡滴使用 16 µm 根网格，基础界面层为 L2。常规目标上限 `structure_level` 在长时组为 L2，在复算组为 L3。颈部目标 `neck_cells: 10` 可以越过该上限，L4 和 L5 分别为 1 和 0.5 µm。每 4 步重新评估。**两组长时计算和复算均未识别出合格颈部，实际最高分别为 L2 和 L3。** 在薄膜已经欠分辨后，仅提高颈部允许层数无法恢复丢失的界面。

![周期液丝在 0 至 20 ns 的几何判定和实际加密层](instability/neck_flow/flow.png)

[独立周期液丝](instability/neck_flow/input.yaml)设置根网格 4 µm，目标跨颈部 20 格。图中左右端在周期方向相接，对应同一个颈部。40 步共 20 ns 的演化期间，每个采样帧均有 436 根投影柱被判为颈部，均处于 L5，格距 0.125 µm。L4 格距为 0.25 µm。[层级记录](instability/neck_flow/levels.csv)中柱数只描述加密覆盖，单个颈部跨越多柱。这个短算例验证时间推进时能维持局部加密，未推进到夹断。[静态解析颈部图](instability/neck.png)另展示目标从 24 格改为 48 格后，同一几何由 L4 加到 L5 的两次重网格。

## PBS 运行记录

CPU，Kokkos SERIAL，conda OpenMPI 4.1.6，单进程单线程。作业按单节点当时可分配核数提交。下表中的体积误差是整个算程相对初始液量的最大绝对漂移。所有算例的体积分数保持在 [0,1]，每步最大绝对散度与步长的乘积均小于 $10^{-10}$。

| 输入 | PBS 作业 | MPI 进程 | 步数 | 时长 | 最大体积误差 |
| --- | --- | ---: | ---: | ---: | ---: |
| [扰动](instability/driven/input.yaml) | [167239](instability/driven/history.csv) | 14 | 203 | 8 µs | 1.22 × 10⁻¹³ |
| [无扰动](instability/control/input.yaml) | [167240](instability/control/history.csv) | 4 | 203 | 8 µs | 2.13 × 10⁻¹³ |
| [细网格扰动](instability/refined/input.yaml) | [167244](instability/refined/history.csv) | 14 | 146 | 4 µs | 1.12 × 10⁻¹³ |
| [周期液丝](instability/neck_flow/input.yaml) | [167255](instability/neck_flow/history.csv) | 10 | 40 | 20 ns | 3.52 × 10⁻¹⁵ |

记录帧中所有锡滴液柱横向边界的最大绝对坐标为 188 µm，计算域半宽为 384 µm。公开的输入和诊断表见 [受驱组](instability/driven)、[对照组](instability/control) 与 [加密组](instability/refined)。

作业 167238 在 8 个 MPI 进程上通过全部 52 项不可压缩 VOF 测试，167254 通过 6 项 Python 测试。另用 Euler 构建检查共享激光模块，作业 167261 在 2 个 MPI 进程上通过全部 17 项激光回归测试。重现时在已分配的单节点 PBS 作业中运行，`root` 指向集群上的源码目录，以下假设已安装项目依赖、NumPy 和 Matplotlib。各算例分别用独立目录。

```bash
conda activate hpc
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1
np=$(wc -l < "$PBS_NODEFILE")
app="$root/build/ins-vof"
doc="$root/docs/ins_vof"
cmake -S "$root" -B "$app" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DHELIOSK_DIM=3 -DHELIOSK_MODEL=ins_vof -DCMAKE_CXX_COMPILER="$CXX" \
    -Dyaml-cpp_DIR="$root/extern_libs/install/yaml-cpp/lib/cmake/yaml-cpp" \
    -DMPI_CXX_COMPILER="$CONDA_PREFIX/bin/mpicxx" -DMPIEXEC_EXECUTABLE="$CONDA_PREFIX/bin/mpiexec"
cmake --build "$app" --parallel "$np"
mpiexec -np "$np" "$app/heliosk_tests" --order decl
python "$root/test/vof/test_rim_instability.py" -v
for case in driven control refined neck_flow; do
    mkdir -p "$case"
    (cd "$case" && mpiexec -np "$np" "$app/heliosk" "$doc/instability/$case/input.yaml")
done
for case in driven control refined; do
    p="$case/tin_instability"
    python "$doc/rim_instability.py" "$p" "$case" --base-dx 1.6e-5
    python "$doc/fragment_sensitivity.py" "$p" "$case/sensitivity.csv" --binary "$app/extract_vof_slice"
done
python "$doc/rim_figures.py" driven . --control control
python "$doc/rim_figures.py" refined refined --geometry refined/tin_instability/geometry.csv
python "$doc/instability_figures.py" driven/tin_instability . --binary "$app/extract_vof_slice"
python "$doc/instability_figures.py" refined/tin_instability refined --binary "$app/extract_vof_slice"
python "$doc/amr_figures.py" neck_flow/tin_filament_amr neck_flow/flow.png --steps 0 20 40
```
