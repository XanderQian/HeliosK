# 激光反冲压力冲量与锡滴展平

[解析球面入射云图](laser/laser_vof.png) · [PLIC 入射云图](laser/laser_plic.png) · [算例输入](../../examples/tin_laser_3d.yaml) · [云图脚本](laser_figures.py)

## PBS 实算记录

| 作业 | 首次入射几何 | 进程数 | 脉冲后时间 | 吸收量 | 轴向推进速度 | 最大液量相对漂移 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 167205 | [解析球面](laser/laser_balance.csv) | 14 | 2.00 µs | 0.32962 mJ | 20.265 m/s | 3.45 × 10⁻¹⁴ |
| 167206 | [AMR 叶单元 PLIC](laser/plic_balance.csv) | 4 | 0.20 µs | 0.32859 mJ | 20.210 m/s | 1.92 × 10⁻¹⁵ |

主算例的[逐帧几何量](laser/measurements.csv)来自 11 帧 Silo 数据。2.00 µs 时最大液缘半径为 83.74 µm，中心 16 × 16 µm 方窗内的投影厚度为 18.38 µm。图中只展示早期展平。两次求解都通过体积分数、散度、体积和光学能量检查。8 进程 INS-VOF 回归通过 38 项，原有 2D、3D Euler 激光分支各通过 17 项。

光线命中后的吸收面能量、压力冲量和速度场均取自此次计算。

## 工况和适用范围

使用 [Liu 等的图 2 与表 I](https://doi.org/10.1103/PhysRevFluids.7.083601) 中 67 µm、7 mJ 工况的光学参数。1064 nm 激光沿 +z 方向照射球心，脉宽为 10 ns FWHM，光斑强度半高全宽直径为 135 µm。光束采用准直近似。代码的高斯光斑写成 exp[−(r/a)²]，因此 a = 135 µm / (2√ln 2)。有限孔径内的光线权重之和为 1。高斯时间波形截取峰值前后各 3 个标准差，在截取区间内归一化至指定脉冲能量。

这是脉冲后的不可压缩计算。脉冲期间将界面固定在初始形状，求出压力冲量后一次性设置速度。液滴推进速度由冲量的一阶球谐给出，流场在去除该平动后的惯性系中演化。时间零点是加载完成时刻。后续 AMR 重网格仅做状态转移与投影，不重复施加激光。

**物理限制**　吸收率 0.30 和经验反冲系数为示例输入。波长随光束配置传入，本例的吸收率不随波长、温度和入射角变化。模型未求解等离子体屏蔽、热传导、相变失重、冲击波或空化。不能把本次输出解读为已标定的实验预测。若在光线之外还需要等离子体体吸收，请参阅[可压缩分支的激光模块](../laser.md)。

## 从光线到动量

1. `laser.coupling: pressure_impulse` 使用与可压缩分支共用的脉冲积分和光束采样。每束光取关联脉冲的全能量。多个光束共用一个脉冲编号时，能量按光束数累加。不要同时指定非零 `droplet.propulsion` 或预设周向扰动。
2. `surface: sphere` 取解析球面第一个入射交点。`surface: plic` 由各进程在本地叶块重构 PLIC 多边形，取 MPI 全局最近入射交点。两种路径均将交点映射至参考球的等面积分区，按极角余弦与方位角作守恒分配。斜入射通过光线命中投影面积体现。未吸收部分按反射离开系统，不做二次照射。
3. 同时入射的吸收辐照度先求和。反冲压力满足
   \[
   p_a=p_* (I_{\mathrm{abs}}/I_*)^\beta,\qquad J_s=\int p_a\,dt .
   \]
   示例取 \(p_*=10^9\,\mathrm{Pa}\)、\(I_*=10^{13}\,\mathrm{W/m^2}\)、\(\beta=1\)。此时每单位吸收面能量产生 \(10^{-4}\,\mathrm{s/m}\) 的冲量系数，固定能量和光斑下改变脉宽不会改变总冲量。非线性指数使用分段时间积分，先求区间平均功率再代入压力定律。
4. 球面压力冲量展开为实球谐，包含正弦与余弦两种相位。各阶按 \((r/R_0)^\ell\) 延拓入球内以满足 \(\nabla^2 J=0\)。由 \(-\nabla J/\rho_l\) 计算初始速度。零阶无速度贡献，一阶作为推进速度单列，二阶及以上负责形变。初始相动量按各相体积和质心组装，再由现有 AMR 投影得到无散面速度。
5. `droplet.degree` 控制球谐截断阶数，在激光路径中支持 2–32 阶。球面分区 `latitudes` 和 `azimuths` 分别至少取 2 倍阶数及 2 倍阶数加 1。示例采用 12 阶，64 × 96 个分区，4,194,304 条光线。光斑或压力中的细尺度可能受光线采样和球谐截断影响。

## PBS 复现

在 PBS 分配的单个 CPU 节点内，启用 conda hpc 环境，使用已构建的三维 `ins_vof`，运行目录从仓库根目录开始。每个 MPI 进程使用一个线程。绘图需 NumPy、PyYAML、Matplotlib 及中文字体。

```bash
root="$PWD"
app="$root/build/ins-vof"
run="$root/build/laser-vof/$PBS_JOBID"
mkdir -p "$run"
cp examples/tin_laser_3d.yaml "$run/input.yaml"
cd "$run" || exit 1
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
mpiexec -np "$(wc -l < "$PBS_NODEFILE")" "$app/heliosk" input.yaml
python "$root/docs/ins_vof/laser_figures.py" tin_laser figures \
    --binary "$app/extract_vof_slice" --input input.yaml
```

主算例使用解析球面和 14 个 MPI 进程，终止时刻 2.00 µs。独立的 4 进程 PLIC 对照使用同一输入，将 `laser.surface` 设为 `plic`，将 `time.end` 改为 2.0e-7 s，`output.plot_interval` 改为 10。两组均使用一级动态 AMR，最细格长 2 µm。

## 输出含义

- `laser_balance.csv` 记录总入射、未命中、吸收、反射能量和三分量推进速度。未命中、吸收与反射三项之和应等于总入射能量。
- `laser_surface.csv` 逐分区记录球面单位外法向、入射和吸收面能量、原始压力冲量与球谐投影后的压力冲量。分区面积为球面总面积除以分区数。投影会在陡峭边缘产生截断振荡。
- 图 A 使用吸收面能量，图 B 使用投影后的压力冲量。图 C 取初始投影后的液相速度模。图 D 按 AMR 叶单元沿 z 积分体积分数。图 E 为 y = 0 正侧的网格截面。图 C、D、E 直接读取 Silo 数据，图 D 还与逐步液量记录核对。
