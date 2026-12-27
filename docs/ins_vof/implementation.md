# 三维不可压缩几何 VOF 的构建与验收

[技术路线和基线截面](main.tex) · [偏心静滴](../../examples/tin_static_3d.yaml) · [液滴展平](../../examples/tin_spreading_3d.yaml) · [周期液丝](../../examples/tin_filament_3d.yaml) · [求解器入口](../../src/solver/incompressible_vof.cpp)

## 构建与运行记录

本页的验收数据来自接入 HYPRE 之前的版本。当前 `ins_vof` 需要 HYPRE 3.2 或更高版本。已有 CPU 构建可用 `JOBS=2 ./scripts/build_extern_libs.sh hypre-cpu` 补装依赖，再重新配置 CMake。详见[构建指南](../guide.md#two-phase-flow)。

以下是本次 macOS arm64 构建配置。使用 Apple Clang、Homebrew Open MPI 和 Kokkos Serial。每个进程在 CPU 上运行一个线程，8 个进程合计使用 8 个 CPU 核心。依赖已安装到仓库的 `extern_libs/install` 中。全新环境可参考[依赖构建步骤](cpu-mpi.md)，将编译并发度设为 8，关闭 Kokkos CUDA 和 OpenMP。

```bash
# 在仓库根目录下
env -u CONDA_PREFIX cmake -S . -B build/ins-vof -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DHELIOSK_DIM=3 -DHELIOSK_MODEL=ins_vof \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DCMAKE_PREFIX_PATH="$PWD/extern_libs/install/catch2" \
  -Dyaml-cpp_DIR="$PWD/extern_libs/install/yaml-cpp/lib/cmake/yaml-cpp" \
  -DMPI_CXX_COMPILER="$(command -v mpicxx)" \
  -DMPIEXEC_EXECUTABLE="$(command -v mpiexec)"
cmake --build build/ins-vof --parallel 8
ctest --test-dir build/ins-vof --parallel 8 --output-on-failure
(
  cd build/ins-vof || exit 1
  export OMP_NUM_THREADS=1
  mpiexec -np 8 ./heliosk ../../examples/tin_static_3d.yaml
  mpiexec -np 8 ./heliosk ../../examples/tin_spreading_3d.yaml
  mpiexec -np 8 ./heliosk ../../examples/tin_filament_3d.yaml
)
```

CTest 在 8 进程下顺序运行 `vof_mpi` 和 `tin_mpi`。前者执行 `heliosk_tests --order decl`，后者运行 [30 ns 短算例](../../examples/tin_droplet_3d.yaml)。三个 YAML 输入各生成独立的时间序列。保留不同版本的结果时请使用不同的工作目录或 `output.directory`。

## 表面张力与曲率验收

8 个 MPI 进程上各通过 29 项测试。以下对照保持锡滴初值、物性、网格、步长和投影容差相同。偏心静滴半径 33.5 µm，球心偏移 (1.1, −1.6, 0.7) µm，密度比 10⁴，σ = 0.54 N/m。最细格长 4 µm，运行 40 步至 0.40 µs。初始速度与压力冲量均为零。

| 指标 | 原实现 | 更新后 |
| --- | ---: | ---: |
| 全程所有叶单元的最大速度模，m/s | 0.081365 | 0.013589 |
| 末帧 Young–Laplace 压差相对误差 | 0.42274% | 0.18949% |
| 末帧曲率相对误差的均方根 | 4.0219% | 0.5241% |
| 末帧曲率相对误差最大值 | 26.8062% | 3.6214% |
| 全程液体体积相对变化最大值 | 9.14×10⁻¹⁵ | 2.73×10⁻¹⁵ |

压差取 `C=1` 与 `C=0` 两组单元各自按体积加权的平均压力之差，理论值为 2σ/R。曲率统计取 `10⁻¹⁰ < C < 1−10⁻¹⁰` 的混合格，对 κR/2−1 逐格等权计算。该范围只用于误差分析。首帧尚未施加毛细力，不用于压差统计。寄生流在末帧仍在发展，这组数据只反映短时误差。

- [静球单步测试](../../test/solver/test_incompressible_vof.cpp)使用独立的无量纲工况，在 r < 0.6R 和 r > 2R 的区域测压。首步压差相对误差 0.19194%，峰值面速度 4.29×10⁻⁶，法向散度回退为零。
- [毛细驻波测试](../../test/vof/test_curvature.cpp)检查 12 步内的恢复方向、位移、液量和散度。有限水深理论给出 ω² = σk³ / [ρₗ coth(kHₗ) + ρg coth(kHg)]。首步加速度为理论值的 0.96866 倍，12 步位移为用相同时间推进次序得到的短时参考值的 0.96550 倍。完整周期的频散和衰减仍待测量。
- [投影测试](../../test/vof/test_pressure_projection.cpp)分别检查给定常曲率的粗细交界平衡、微量残留与有效零曲率。另有平面跳跃跨 MPI 块边界、单元平均四次曲面和 [PLIC 切面几何](../../test/vof/test_paraboloid.cpp) 测试。

## 已跑通的两个独立实验

![液滴在冲量后展平，以及带两个波长的周期液丝颈缩和断裂](sections.png)

上图保留更新前的基线截面，表中列出更新后结果。上排为液滴的 xz 截面，下排为周期液丝的 xy 截面。取中面正侧的单元平均液相体积分数，坐标单位为微米。下排左右边界在物理上相连。两排采用独立初值和不同的数值外相，不能拼接成同一颗液滴的时间序列。

| 工况 | 数值设置 | 实测结果 |
| --- | --- | --- |
| 锡滴早期展平 | 直径 67 µm，推进速度 19.7 m/s，角宽 1.5 rad，六阶方位扰动 1%，密度比 10⁴ | 60 步到 0.60 µs，叶块从 120 增至 288。液相相对质心的径向均方根从 21.25 增至 31.27 µm，轴向均方根从 15.02 降至 8.96 µm。全程液相体积最大相对变化 3.37×10⁻¹⁵。 |
| 周期液丝 | 初始平均半径 4 µm，长 80 µm，2 个波长，半径调制 40%，密度比 10³ | 306 步到 6.00 µs。1.82 µs 帧仍连通，2.71 µs 帧已出现两个主要连通体。末帧两者等效半径约为 7.91 和 7.90 µm。全程液相体积最大相对变化 2.89×10⁻¹⁴。 |

两个工况都满足 `0 ≤ C ≤ 1`。用每个已接受时间步的步长乘投影后的最大绝对面散度，最大值低于 10⁻¹¹。统计量中含全部单元的液相体积与连通域阈值体积定义不同。

展平算例最细格长 4 µm，初始直径仅约 17 格。末步 1871 个混合格中，完整高度 1374 个，局部高度 96 个，切面拟合 280 个，同侧延拓 120 个，法向散度 1 个。原实现为 863/1867 个法向散度回退。延拓依赖邻格，不能计为独立几何测量。

**分辨率限制。** 周期液丝初始最窄处直径仅 4.8 格。原实现到 2.73 µs 仍连通，3.45 µs 已夹断。新算法下首次观察到分离的帧提前，末帧仍有 1361/4264 个混合格使用法向散度。计数包含极小相分数单元。要推断夹断时间与卫星滴数，需加密颈部、缩小输出间隔并核对网格和时间步收敛。

## 输入与实现

所有输入采用 SI 单位。字段由 [droplet_input.hpp](../../src/vof/droplet_input.hpp) 解析，未知键会报错。

| 分组 | 语义 |
| --- | --- |
| `mesh` | `low_corner` 和 `high_corner` 设定域，`num_cells` 为根网格尺寸。单元须为正方体。`periodic` 逐方向设置周期性，关闭时为不可穿透自由滑移壁。液滴初始时应在域内。 |
| `amr` | `enable` 选择是否加密。`max_level` 为最大层级。`block_cells` 每向至少 8 格、整除根网格，开启 AMR 后须为偶数。`regrid_interval` 指定重网格步数间隔。 |
| `amr.geometry` | 可选。[几何加密](geometry_amr.md)沿指定轴测量液层，分别设置薄膜、液缘和液丝的跨厚度格数。省略时保持全界面最高级加密。 |
| `phases` | `rho_liquid`、`rho_gas` 为正密度，`mu_liquid`、`mu_gas` 为动力黏度，`sigma` 为常表面张力。外相是数值模型，外相密度和黏度需要扫描。 |
| `droplet` | `center`、`radius` 规定球形初值。`propulsion` 指定压力冲量归一化的推进速度，默认使用随滴坐标，`velocity` 为另加的统一平移速度。入射来自负 z 方向。`width` 是弧度，`degree` 为勒让德截断阶数。`mode` 和 `perturbation` 指定方位扰动。 |
| `droplet.length` | 正数表示沿 x 的有限液丝，长度只计中间圆柱段，两端各加半球。关闭冲量和周期波动。 |
| `droplet.waves` | 正整数表示沿 x 周期液丝的波数，须开启 x 周期边界并关闭冲量和有限段长度。半径为 `R[1 + a cos(2π n (x−x₀)/Lx)]`，`a = modulation` 取值为 `[0,1)`。 |
| `time` | `end` 为终止时刻，`max_dt` 为步长上限。`cfl` 不超过 0.5。实际步长还受最细格黏性和毛细时间限制。提前达到 `max_steps` 会报错。 |
| `projection` | `tolerance` 控制最大绝对面散度乘步长。`max_iterations` 限制 PCG 次数。不收敛时终止，不接受该步。参见 [HYPRE 配置](../guide.md#pressure-projection-with-hypre)。 |
| `output` | `directory` 相对于运行目录。`plot_interval` 为输出间隔，0 时关闭 Silo。`fragments` 开启连通体 CSV。初态与终态总会记录诊断。 |

[界面几何](../../src/vof/plic.hpp)使用解析半空间体积、截距逆解和候选平面残差。[输运](../../src/vof/advection.hpp)轮换六种方向顺序，每个整步冻结压缩修正与投影面速度。单相区域可用受限线性速度重构，混合格及相邻界面模板使用供体速度，避免液相几乎排空时在轻相留下动量误差。显式黏性通量使用完整对称应力张量。

### 曲率与毛细压力

1. [高度函数](../../src/vof/curvature.hpp)沿液相指向气相，液滴取正曲率。以当前格中心为共同原点，向两侧各查找至多 4 格，遇到相应纯相即停。剔除反向过渡和无法封闭的列。按法向分量从大到小尝试列方向，优先使用完整 3×3 模板。光滑区域借助外圈 12 列修正单元平均和差分的主误差。外圈不可靠时保留紧凑模板。仅部分对角列有效时，用十字列求轴向导数，以可用对角列求混合导数。
2. 高度不足时，[抛物面拟合](../../src/vof/paraboloid.hpp)将邻近 PLIC 切面投影到局部切平面，利用面积、质心与二阶矩作加权 QR 拟合。法向夹角与弦方向用于排除薄膜另一侧。至少需要 7 个切面，并检查条件数、拟合残差和局部斜率。
3. 通过 MPI 交换原始结果。每个界面格仅使用一层邻格中法向点积至少 0.5 的可靠高度或拟合结果，按切割比例、法向一致性和距离加权。完整高度的相对权重设为 4，局部高度和拟合设为 1。这是数值选择。缺少局部估计时只延拓一次，仍然缺失才保留法向散度。延拓值不会继续向外传播。
4. 毛细压力冲量取 $\Delta t\,\sigma\kappa_f(C_R-C_L)$，与压力项使用相同面系数和粗细面平均。有效混合格优先于微量残留，两侧均有效时取平均。零曲率有效。若界面恰好落在两个纯相格之间，取两侧单边估计的均值。几何判别不截断 C，也不修改输运通量。

[压力投影](../../src/vof/pressure_projection.hpp)将叶单元上的复合算子交给 HYPRE PCG 求解，使用 BoomerAMG 预条件，压力按体积加权去均值。2:1 交界以一个粗面耦合四个细面的平均压力。中心动量按两侧面速度改变量的平均值更新，散度约束作用于输运面。重网格后从迁移的动量重建面速度，再做一次无毛细载荷的投影。初态的投影压力不作为物理压力输出，首帧 `p` 置零。

[AMR 标记和迁移](../../src/vof/refinement.hpp)复用 Cabana 树、MPI 分区、幽灵格交换和面通量同步。保护带覆盖每块混合格、纯相跳跃及未来位移，在各自目标层扩展 `5 + ceil(cfl × regrid_interval)` 格。混合父格按 PLIC 切割，子格继承父格速度，限制时平均体积分数和动量。几何加密模式下，粗细交界处按父格 PLIC 切分细层虚拟供体，在子格内重构扫掠面，再用细面通量同步粗面。各层仍使用统一时间步。

## 输出检查

- `plt.visit` 依次索引多块 Silo 文件。可查看 `C`、`p`、`curvature`、`curvature_method`、`u/v/w`、`rho`、`div_u` 和 `amr_level`，以 `C=0.5` 作等值面。除直接接触另一纯相的单元外，纯相格的曲率为零。
- `history.csv` 每步记录网格数、投影迭代、总体积和相对变化、体积分数极值、最大面散度、速度、总动量、动能、液体质心、径向与轴向均方根和曲率计数。周期域整体矩按原始坐标积分。下表前五项之和为全部混合格数量。`aligned` 单独计数，表示相邻纯相跳跃两侧的单元数。

| CSV 字段 | Silo 的 `curvature_method` | 含义 |
| --- | ---: | --- |
| `height` | 0 | 完整高度模板 |
| `partial` | 1 | 局部高度模板 |
| `fallback` | 2 | 法向散度 |
| `paraboloid` | 3 | PLIC 切面拟合 |
| `extended` | 4 | 同侧邻格延拓 |
| `aligned` | 0–4 | 纯相跳跃处保留实际方法编号 |
| 无 | −1 | 远离界面的纯相 |

- `fragments.csv` 用 `C ≥ 0.5` 和六面相邻关系连接跨进程、跨层或周期边界的单元。体积按入选单元的 `C ΔV` 求和。每帧独立按体积排序，编号不会追踪粒子轨迹。
- 在仓库根目录执行 `build/ins-vof/extract_vof_slice build/ins-vof/tin_spreading/plt00060.silo y 0` 可得到截面矩形和液相体积分数。用 `python3 docs/ins_vof/sections.py` 从两个算例重新生成本页插图，需 NumPy 和 Matplotlib。

本模型从压力冲量后的速度场出发。没有计算光吸收、烧蚀、相变或早期可压缩冲击。若实验为超短脉冲致空化与剥落，需要另给可压缩阶段的交接条件。
