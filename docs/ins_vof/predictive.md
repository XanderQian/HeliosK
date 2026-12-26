# 锡滴预测式加密、检查点续算与薄膜拓扑

[三维输入](../../examples/tin_predictive_3d.yaml) · [求解器](../../src/solver/incompressible_vof.cpp) · [检查点格式](../../src/io/vof_checkpoint.hpp) · [几何判据](geometry_amr.md) · [孔与桥的判据](sheet_topology.md)

本阶段检查重启前后是否保持相同的输运状态、局部加密是否提前响应变薄趋势，以及如何从轴向投影中排除可疑破孔。整滴短程试算和上一轮 8 µs 复核是两组不同的数据。旧算例没有保存投影后的全部面速度，不能从 Silo 精确重启。

## 整滴短程验收

PBS 167297 使用 14 个 MPI 进程推进 48 步至 **0.34318 µs**。第一段保留了真实激光输入和完整计算域。叶块数从 1,192 增加到 4,776。初始含液层为 L3，第 16 步观察到外圈 L4，第 24 步观察到 L5。末帧主液体投影不足两格的面积占 1.56%，相对液量漂移为 −4.27 × 10⁻¹³。第 0、40、48 步 Silo 输出在 C ≥ 0.1、0.3、0.5 三个阈值下均为一个三维面连通体。

![三维锡滴早期展平](predictive/167302/shape.png)

下图依次给出实测厚度、一个重网格间隔内的预计厚度损失和实际层级。此时外圈存在有横向支撑的变薄区，尚未满足独立的薄膜、液缘、液丝或颈部形态判据。右列表现为外圈加密，不能据此宣称液丝已经出现。

![厚度、预测减薄量与真实占液网格层级](predictive/167302/forecast.png)

PBS 167303 使用 4 进程读取第 40、48 步存档，将物理终点设为对应存档时刻，仅关闭预测重新输出诊断。逐层对齐后，位置、厚度、形态和实测层级均相同。下表统计开启预测后提高请求层级的液层记录数。它们可与相邻块的加密请求重叠，不等于新增块数。

| 步 | 液层记录 | 请求提高至 L4 | 请求提高至 L5 | 单层最大预计减薄 | 读回动能相对差 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 16,468 | 0 | 176 | 0.615 µm | 3.33 × 10⁻¹⁵ |
| 48 | 17,545 | 19 | 187 | 0.605 µm | 1.67 × 10⁻¹⁵ |

第 48 步生成的检查点为 `tin_predictive/chk00000048.hkv`。此阶段没有推进到 4 µs。要评估持续欠分辨是否缓解，需要在接近原算例失去分辨率的 3.57 µs 区间做等时刻对照。

[逐步求解记录](predictive/167297/history.csv) · [层级和分类图](predictive/167297/levels.png) · [厚度云图](predictive/167302/thickness.png) · [分辨率](predictive/167297/film_resolution.csv) · [拓扑计数](predictive/167297/topology_history.csv) · [三维连通性](predictive/167302/sensitivity.csv) · [预测开关对照](predictive/167303/forecast_comparison.csv)

## 分级和预测

沿用 67 µm 锡滴、7 mJ 激光、10 ns 脉宽、6 阶光斑和 10 阶冲量扰动。气相密度仍取 7 kg/m³，烧蚀压力沿用经验参数。新输入的目标终点为 4 µs。先对短时间段做检查，避免把分辨率或初始载荷的变化误判为物性变化。

| 区域 | 配置 | 层级 | 16 µm 根网格对应格宽 | 跨厚度目标 |
| --- | --- | ---: | ---: | ---: |
| 一般界面 | `interface_level` | L3 | 2 µm | 保护界面 |
| 提前保护的薄膜与液缘 | `structure_level` | L4 | 1 µm | 厚度降至 16 µm 时触发 |
| 薄膜及有支撑的过渡层 | `film_level` | L6 | 0.25 µm | 6 格 |
| 液缘 | `rim_level` | L5 | 0.5 µm | 10 格 |
| 液丝 | `ligament_level` | L6 | 0.25 µm | 10 格 |
| 颈部 | `neck_level` | L7 | 0.125 µm | 12 格 |

各类层级是该类请求的上限。满足格数要求时使用较粗层。相邻高层保护带和八叉树 2∶1 平衡也会影响实际层级。薄膜厚度低于 1.5 µm 时，L6 自身也无法保证 6 格。实际分辨率按 `level` 还原，投影方格的 `dx` 只用于面积。旧输入默认不开预测。前三类的空缺上限继承 `structure_level`，颈部继承 `max_level`。设置 `neck_cells: 0` 会关闭颈部分类。

令法向为 \(n\)，依次遍历同一连通液层中的单元。记 \(w_i^\pm\) 为速度投影后高、低两侧 MAC 法向速度。在厚度方向横向速度差较小的近似下，利用不可压缩约束预测变薄。

\[
H=\sum_i C_i\Delta_i,\qquad
\widehat{D_t H}=\sum_i C_i(w_i^+-w_i^-),\qquad
H_p=\max\left(0,H+N_r\Delta t_{\rm last}\min(0,\widehat{D_t H})\right).
\]

- 对同一液层的不同块和 MPI 分区，先合并带符号的应变积分，再截取变薄部分。刚体平移对结果无贡献。首帧没有历史步长，取 \(H_p=H\)。时间跨度用上一步步长与重网格间隔 \(N_r\) 的乘积估计。
- [几何识别](../../src/vof/sheet_geometry.hpp)仍用实测厚度。预测值只参与分辨率请求，不会改写体积分数或人工制造破孔。颈部仍须有两侧肩部和至少两格的实测腰部。该近似对翻卷液层和强横向剪切存在局限。
- 从基础层起选满足 \(H_p\ge N\Delta_\ell\) 的最粗层。退粗须额外满足 1.15 倍裕量。有横向液体支撑的过渡带参与薄膜预算。16 µm 触发层在已加密时保持到 18.4 µm。每 4 步重网格，额外留出 7 格保护带。一次重网格内若要多次划分，[标记过程](../../src/vof/refinement.hpp)只在首轮使用原网格的 MAC 速度，后续按物理坐标保留额外请求。
- `geometry.csv` 的 `target` 是下一次重网格的请求，`level` 是该层当前最粗占液单元层级。开启预测时增加 `half_span` 和 `predicted_thickness`，单位均为米。前者给出含液单元区间的半宽，后者是 \(H_p\)。不要用区间全宽代替体积分数积分。

## PBS 分段续算

从仓库根目录提交单节点 PBS 作业，预先在 `build/ins-vof` 构建三维求解器。下例使用 hpc 环境中的 Open MPI、Kokkos Serial 及每进程一个线程。绘图需要 Python、NumPy 和 Matplotlib。两段各运行 48 步，使用同一次资源分配。分开提交时将检查点路径指向前一作业的绝对路径。

```bash
set -eo pipefail
: "${PBS_JOBID:?Run in a PBS allocation}"
conda activate hpc
cd "$PBS_O_WORKDIR"
root="$PWD"
APP="$root/build/ins-vof"
JOBS=$(wc -l < "$PBS_NODEFILE")
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1
mkdir -p "$root/build/runs"
mkdir "$root/build/runs/$PBS_JOBID"
cd "$root/build/runs/$PBS_JOBID"
cp "$APP/heliosk" solver
sed '/^time:/a\  segment_steps: 48' "$root/examples/tin_predictive_3d.yaml" > first.yaml
mpiexec -np "$JOBS" ./solver first.yaml > first.log 2>&1

sed -e 's/directory: tin_predictive/directory: second/' \
    -e '$a restart: tin_predictive/chk00000048.hkv' first.yaml > second.yaml
mpiexec -np "$JOBS" ./solver second.yaml > second.log 2>&1
python "$root/docs/ins_vof/sheet_topology.py" tin_predictive report \
    --resume second --base-dx 1.6e-5 --interval 8 --plot
python "$root/docs/ins_vof/amr_figures.py" second report/forecast.png --forecast
```

| 配置项 | 含义 |
| --- | --- |
| `output.checkpoint_interval` | 默认 0 关闭。正数时每隔指定全局步数写出，段末和物理终点也写出。 |
| `output.checkpoint_keep` | 默认保留最近 2 份成功发布的检查点，示例保留 3 份。在同一检查点目录从已记录的最新检查点续算时，轮换跨段生效。各段使用独立目录时保留旧段存档。 |
| `time.segment_steps` | 每次启动最多推进的步数。默认 0 表示直接朝 `time.end` 推进。分段需打开检查点。全局步数保护仍由 `max_steps` 控制。 |
| 顶层 `restart` | 已发布的 .hkv 文件路径，或从独立 `checkpoint.directory` 选择 `latest`。相对路径从求解器工作目录解析。续算的 `output.directory` 必须为空或尚未创建。 |

检查点写在完整投影步之后。文件保存时刻、全局步号、上一步步长、压力迭代数、初始液量、相参数、根网格、周期性、Morton 顺序叶块表、逐格 \(C,\rho\mathbf u,p\) 以及每个块三向投影面速度，含高端面。各进程按全局编号写入互不重叠的文件区间。每块与元数据均有校验值，所有进程同步关闭后才将 `.part` 改名。中断时选择最近的完整 `.hkv`。格式为当前 CPU 构建的原生二进制，跨端序或不同布局不保证兼容。

恢复时核对网格、边界、物性、时钟、数据长度和校验值，检查叶块覆盖、无重叠、Morton 顺序与平衡，按当前 MPI 进程数重新分配。可提高层级上限，所有已有叶块都必须能装入新网格。重建曲率、晕区和压力算子，保留投影场及六种扫掠次序的相位。重启输入仍需合法的初始参数，初始形状与激光不会重新加载。修改激光或液滴初值需从零开始。若要逐字节复现，保持相同程序、MPI 进程数、数值参数与物理终点，使用 `segment_steps` 分段，以免改变末步截断。

每段 CSV 包含恢复时刻。拼接时以续算段为准，跳过上一段同一步和之后的废弃分支。用 `--resume` 可依次追加多段。单段完整后处理使用 `bash "$root/docs/ins_vof/pre_refine.sh" tin_predictive report "$APP/extract_vof_slice"`，该入口适用根格宽 16 µm、几何和碎片间隔 8 步且有 Silo 输出的整滴算例。

## 旧整滴的拓扑复核

PBS 后处理 167299 读取上一轮作业 167263 原始的 `geometry.csv` 和 `history.csv`。该算例使用 L4 薄膜、L5 颈部上限，尚未启用本轮预测。图中的红色代表按阈值分割出的封闭区域，白圈中黑线为候选液桥截线。

![旧整滴在 8 µs 时的封闭孔、液桥截线和分辨率筛选](predictive/167299/sheet_topology.png)

| 旧算例观测 | 结果 |
| --- | --- |
| 初期恢复后，主液片不足两格面积持续超过 10% | 3.574 µs，第 304 步 |
| 首次出现封闭区域候选 | 4.279 µs，第 360 步，两个均仅占 1 µm²，严格空柱占比为零 |
| 首次检出液桥截线 | 5.967 µs，第 512 步，宽度仅 1 格 |
| 8 µs 末帧 | 14 个候选孔、4 条候选液桥，主液片不足两格面积占 56.78% |
| 连续三帧通过筛选 | 0 个孔、0 条液桥 |

最早的封闭区域出现在持续欠分辨之后。从这组数据无法确定真实穿孔时刻、液桥断裂或卫星滴产额。孔与主液片的连通性均在非周期 z 投影上判定。检查轴向区间、多层歧义、局部网格分辨率和持续性后，仍需三维界面与加密对照才能作物理解释。

[判据与局限](sheet_topology.md) · [逐帧计数](predictive/167299/topology_history.csv) · [孔的面积与半径](predictive/167299/holes.csv) · [桥宽和截面积](predictive/167299/bridges.csv) · [孔并合、分裂与开口事件](predictive/167299/topology_events.csv)

## 数值回归

PBS 167291 使用 14 核编译，8 个 MPI 进程按声明顺序运行全部 62 项 C++ 测试。PBS 167301 通过 27 项 Python 测试。共享网格修改后另在 PBS 167304 运行 Euler 分支的 17 项激光测试，2 个 MPI 进程全部通过。

- [网格恢复](../../test/amr/test_octree.cpp)和[存档测试](../../test/io/test_vof_checkpoint.cpp)涵盖重新分区、不等长块边、上端面、缺失或重叠叶块、周期边界平衡、截断、校验损坏及物性不匹配。
- [几何测试](../../test/vof/test_sheet_geometry.cpp)包含纯平移、相反应变抵消、周期及粗细分区、两轮预测加密与局部 L5 到 L7 的解析腰部。L7 由给定的局部颈缩几何验证，不能据此推断激光算例已自然形成颈部。
- [拓扑测试](../../test/vof/test_sheet_topology.py)验证规则孔面积、双孔间液桥、向外开口、孔合并与分裂、薄边和轴向不相交、跨网格匹配与重启分支替换。[云图测试](../../test/vof/test_film_resolution.py)检查投影叠加和实际层级。

[短程对照 167294](predictive/167294/restart_comparison.csv)从第 4 步续算到第 10 步。14 进程同分区结果逐字节一致。改为 7 进程后，同步号比较的最大动能相对差为 \(8.39\times10^{-7}\)，最大时间差除以参考段终点为 \(5.42\times10^{-9}\)。重新分区会改变压力迭代和 MPI 浮点归约次序，持续积分时应按物理时间对照。

[重网格对照 167300](predictive/167300/restart_comparison.csv)将恢复点放到第 10 步，穿过第 12 步之后的首次重网格，推进到第 16 步。叶块从 1,192 变为 1,682。14 进程续算与 14 进程连续计算的第 16 步检查点、重叠区间的历史、几何、碎片 CSV，以及拼接后的四份拓扑表均逐字节一致。改为 7 进程后，所有步的块数相同，最大动能相对差为 \(2.24\times10^{-7}\)，最大相对液量漂移为 \(1.39\times10^{-13}\)。这两组短程对照验证了存档和恢复逻辑，未验证长时间界面失稳的分区无关性。

在上述 PBS 环境中，另建空目录后运行 [续算回归脚本](check_restart.sh)可重复第二组对照。脚本会保存原始存档并检查旧文件轮换、跳过激光、同分区的逐字节比较、变分区的体积分数与动能、拓扑拼接。

```bash
bash "$root/docs/ins_vof/check_restart.sh" "$APP/heliosk"
```
