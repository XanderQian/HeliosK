# 在本机用 CPU 和 MPI 运行 HeliosK

这次构建使用 macOS arm64、Apple Clang 17、CMake 4.2.3 和 Homebrew Open MPI 5.0.9。可执行文件是 `build/cpu-mpi/heliosk`，编译模式为 Release、三维、可压缩 Euler。每个 MPI 进程使用 Kokkos Serial，进程间由 MPI 分块并行。CUDA 和 OpenMP 均关闭。本页记录可压缩求解器及 AMR 的历史基线。三维不可压缩 VOF 的本机 8 核命令见[实现与验收](implementation.md)。

## 直接运行

从仓库根目录执行。算例在构建目录下运行，输出写入 `build/cpu-mpi/output/sod_amr_l3/`。

```bash
(
  cd build/cpu-mpi || exit 1
  mpiexec -np 2 ./heliosk ../../examples/sod_amr.yaml
)
```

两进程实测从初始间断演化到 `t=0.2`，共 563 步，末态 30 个叶块。七个 Silo 文件列在 `output/sod_amr_l3/plt.visit`。这是准一维激波管，专门用于检查并行推进、重网格和输出。

## 重新构建

已有依赖和配置时，执行 `cmake --build build/cpu-mpi --parallel 4` 即可。并行编译任务数与运行时 MPI 进程数独立设置。

若从全新检出开始，请先确保命令行有 Apple 开发工具、Make、Git、curl、sha256sum、CMake 3.28 或更高版本和同一套 Open MPI 的 `mpicxx`、`mpiexec`。以下命令从仓库根目录执行。各依赖安装在仓库的 `extern_libs/install/`。脚本默认仍用 Ninja 和 OpenMP，这里显式选择 Unix Makefiles 和 Serial。初次运行会下载源代码，`KOKKOS_UPDATE=0` 会保留已下载的 Git 检出。

```bash
env -u CONDA_PREFIX CMAKE_GENERATOR="Unix Makefiles" JOBS=4 \
  KOKKOS_ARCH=NONE KOKKOS_OPENMP=OFF KOKKOS_UPDATE=0 \
  bash scripts/build_extern_libs.sh

# 顶层 CMake 配置阶段即要求 Catch2 3。
if [ ! -d extern_libs/src/Catch2/.git ]; then
  git clone --depth 1 --branch v3.8.1 \
    https://github.com/catchorg/Catch2.git extern_libs/src/Catch2
fi
cmake -S extern_libs/src/Catch2 -B extern_libs/build/catch2 \
  -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/extern_libs/install/catch2" \
  -DBUILD_TESTING=OFF -DCATCH_BUILD_TESTING=OFF
cmake --build extern_libs/build/catch2 --parallel 3
cmake --install extern_libs/build/catch2

env -u CONDA_PREFIX cmake -S . -B build/cpu-mpi -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DHELIOSK_DIM=3 -DHELIOSK_MODEL=euler \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DCMAKE_PREFIX_PATH="$PWD/extern_libs/install/catch2" \
  -Dyaml-cpp_DIR="$PWD/extern_libs/install/yaml-cpp/lib/cmake/yaml-cpp" \
  -DMPI_CXX_COMPILER="$(command -v mpicxx)" \
  -DMPIEXEC_EXECUTABLE="$(command -v mpiexec)"
cmake --build build/cpu-mpi --parallel 4 \
  --target heliosk heliosk_laser_tests heliosk_tests
```

本机构建显式指定了 yaml-cpp 0.9.0 的位置，以免 CMake 优先使用 conda base 中的 0.8。Silo 使用 4.12.1，Cabana 使用仓库内的源码。基线为 `ace8e01`，另外三个依赖的分支会移动，本次检出如下。

| 依赖 | 分支 | 测试时的提交 |
| --- | --- | --- |
| Kokkos | develop | `88a5789333367793306d3d8b6e0eb52f7d4340d3` |
| ArborX | master | `4afe1fb15ff31b5f40715238756042bbf828ff74` |
| indicators | master | `3872f37abd90d7557bac5f834bfb45bd6c75259a` |

## 双进程验证和限制

```bash
mpiexec -np 2 ./build/cpu-mpi/heliosk_tests '[amr]~[ibm]' --order decl
ctest --test-dir build/cpu-mpi -R '^(mpi_smoke|mpi_solver|laser_mpi)$' \
  --timeout 120 --output-on-failure
```

独立的 AMR 检查排除了浸入边界（IBM），7 个用例全部通过。CTest 中的 `mpi_smoke` 和 `laser_mpi` 通过，覆盖面更广的 `mpi_solver` 在每个进程上通过 35/37 个用例，因以下两项返回失败。

- [切割单元分类与网格锁定](../../test/ibm/test_cut_cell_mesh.cpp#L23)
- [STL、球体和 Silo 输出的联合算例](../../test/ibm/test_ibm_euler.cpp#L361)

这两个算例在单进程也会触发同一错误。它们指定每个方向 6 个单元的块。[当前 Weno7JS 配置](../../src/config.hpp#L83)需要 4 层幽灵单元，[Cabana 对可细化轴的检查](../../extern_libs/src/Cabana/grid/src/Cabana_Grid_AdaptiveMesh.hpp#L218)要求块长为偶数且至少为两倍幽灵层宽，即 8。这次保留了原始算例、求解器和检查条件。
