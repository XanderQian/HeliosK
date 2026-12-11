# HeliosK project notes

## Known defects

Open GitHub issues are the canonical tracker for confirmed bugs in this repo. At session start run `gh issue list` and cross-check symptoms against it before investigating anything; do not re-investigate known issues from scratch, and do not fix issue-tracked problems unless explicitly asked.

Correctness baseline: macOS CPU builds are the trusted reference.

## Environment

**Never run computation on this local machine** (user rule, 2026-12): the local machine is a weak 2-core/4-thread box for code editing and git operations only. Edit and manage Git locally; all compilation, unit-test runs, and solver jobs must run on the remote cluster (`jlwang2026@10.0.45.7`, repo at `~/HeliosK`; account corrected by the user on 2026-12-09). Sync sources there with rsync and build/test over SSH instead of running local builds. This account's `hpc` environment is at `~/micromamba/envs/hpc`.

Use the conda `hpc` environment for all builds and tests:

```bash
conda activate hpc
```

On the new `jlwang2026` account, initialize the shell explicitly if needed:

```bash
source ~/micromamba/envs/hpc/etc/profile.d/conda.sh
conda activate ~/micromamba/envs/hpc
```

The environment provides the conda-forge GCC toolchain, CMake, Ninja, OpenMPI, and Catch2. Use the conda OpenMPI in this environment; do not mix it with the system Intel MPI wrappers.

## External libraries

Kokkos (`develop`), vendored Cabana (forked from upstream `master` commit `2e52143b6c06`), ArborX (`master`), Silo 4.12.1 (static PDB driver + PMPIO), yaml-cpp 0.9.0, and indicators (`master`) are built by `scripts/build_extern_libs.sh` and installed below `extern_libs/install/`. Rebuild them with:

```bash
conda activate hpc
./scripts/build_extern_libs.sh
```

Kokkos is built with the SERIAL and OPENMP host backends. The default CPU architecture setting is `KOKKOS_ARCH=NATIVE`; override it when building for a different machine, for example `KOKKOS_ARCH=BDW ./scripts/build_extern_libs.sh` or `KOKKOS_ARCH=NONE ./scripts/build_extern_libs.sh`.

### Vendored & Patched Cabana

`extern_libs/src/Cabana` is tracked directly in-tree in the HeliosK repository (forked from upstream `master` commit `2e52143b6c06`). `scripts/build_extern_libs.sh` builds and installs it directly without cloning or re-patching; `CMakeLists.txt` resolves vendored Cabana headers directly from `extern_libs/src/Cabana/{grid,core}/src` ahead of `extern_libs/install/cabana/include` (which still supplies generated `Cabana_*_Config.hpp`). Run `cmake --install extern_libs/build/cabana` if external standalone tools need refreshed installed headers. It already carries the `AdaptiveMesh` extensions plus the two local patches archived under `extern_libs/patches/`:

1. **`cabana_halo_periodic_wrap.patch`**:
   - **Periodic single-rank dimensions work for any width**: in a periodic dimension living on one rank (`dimNumBlock == 1`), halo send-side indices wrap modulo the owned extent, so ghost layers are exact even when the halo width exceeds the dimension's cell count (quasi-1D/2D degenerate directions).
   - **Multi-rank narrow dimensions fail loudly**: halo construction throws `std::runtime_error` if any dimension decomposed over multiple ranks has fewer owned cells per rank than the halo width (previously silent corruption). Pairwise halo exchange can never support that case, by architecture.
2. **`cabana_indexspace_rank5.patch`**: adds Rank-5 `createView` and `createSubview` specializations to `Cabana_Grid_IndexSpace.hpp` so 3D block-packed AMR fields `(block, i, j, k, comp)` share the same `IndexSpace` and time-integrator abstractions as single-grid `Field`s.

### Block-based AMR in `Cabana::Grid` (`AdaptiveMesh`) and `src/amr/`

HeliosK runs a single unified block-parallel solver pipeline built on `Cabana::Grid::AdaptiveMesh<Scalar, Dim>` (`extern_libs/src/Cabana/grid/src/Cabana_Grid_AdaptiveMesh.hpp`, `Cabana_Grid_AdaptiveArray.hpp`, `Cabana_Grid_AdaptiveHalo.hpp`):
- **Cabana infrastructure**: `GlobalMesh<AdaptiveMesh>`, `GlobalGrid<AdaptiveMesh>` (2:1-balanced octree/quadtree with Morton SFC MPI partitioning, `resolveAdaptiveBlockShape` fixed small-block tiling, and `refine_ratio[d] == 1` unrefined degenerate axes), `LocalGrid<AdaptiveMesh>` (block-packed `(block, i, j[, k])` index spaces and cached per-block device geometry), `ArrayLayout`/`Array<..., AdaptiveMesh>` (Rank-5 in 3D, Rank-4 in 2D), `AdaptiveHalo` (`createHalo` overload with two-phase same-level + fine-to-coarse restriction and positivity-admissible TVD MinMod prolongation; executes device-resident pack/unpack kernels directly on the field's memory space, with compact buffer host-staging fallback only when MPI is not device-aware), `AdaptiveFluxSync`, and `transferAdaptiveArrayOnRegrid`.
- **Single unified solver path**: `amr.enable: true/false` (default `false`) toggles `max_level > 0` vs `max_level == 0` on the same `Mesh`/`Field`/`FaceFlux`/`Solver` pipeline (zero dual-code branches; fixed small-block tiling is used even at `max_level == 0`, and `AdaptiveFluxSync` is an O(1) no-op).
- **`src/amr/` (physics criteria & config only)**: holds `AmrConfig` (`amr_config.hpp`) plus the Euler positivity admissibility predicate (`isAdmissibleState`) and dimensionless Lohner density/pressure indicator (`refinement_indicator.hpp`).
- **`src/ibm/` (cut-cell immersed boundary module)**: implements static embedded boundaries via Kokkos-native `ArborX` (analytic particles/shapes + arbitrary ASCII/Binary STL surfaces), Kuhn–Freudenthal Marching Tetrahedra/Triangles, layer-by-layer solid ghost extrapolation matching `ReconstructorType::requiredNumGhost()`, closed-form exact rigid-wall Riemann flux, GPU gather Conservative Mixing, and AMR `max_level` locking around embedded surfaces.
- **Multi-block Silo output (`src/io/silo_writer.hpp`)**: writes `/block_<gid>/mesh`, policy variables, and `amr_level`; `tools/extract_silo_1d.cpp` reads block paths from the root `multimesh`.

### Mesh decomposition

`mesh::makeBlockPartitioner` / `resolveRanksPerDimension` (`src/mesh/partitioner.hpp`) resolve ranks-per-dimension from mesh shape: dimensions are only split when every rank keeps at least `halo_width` cells, others are iteratively pinned to one rank. YAML key `mesh.decompose: [bool x3]` is a per-dimension permission (default all-true = fully automatic); absence means auto. Thin non-periodic directions additionally need boundary fills that tolerate few cells: zero_gradient donor-copy is safe for any width, reflective mirroring is not (`mirror` indices reference nonexistent interior cells when width < halo).

### Analysis tools

`tools/extract_silo_1d.cpp` reassembles quasi-1d Silo plotfiles (per-rank blocks under `/rank_<r>/`) into an x-sorted CSV; compile with `g++ -O2 tools/extract_silo_1d.cpp -I extern_libs/install/silo/include extern_libs/install/silo/lib/libsilo.a -lm`. `tools/plot_sod.py` plots that CSV against the exact Sod Riemann solution; use the **base conda python** (`python3` outside the `hpc` env — hpc has no python, base has matplotlib/numpy).

MPI runs on this machine (2 physical cores, 4 hardware threads) need `mpiexec --use-hwthread-cpus -np 4` — plain `mpiexec -np 4` refuses because OpenMPI counts physical cores as slots.

## Configure, build, and test

```bash
conda activate hpc
cmake --preset release
cmake --build --preset release
```

The release preset writes `compile_commands.json` to `build/release/`. The project `.clangd` file reads that compilation database and also contains machine-specific conda include paths, so regenerate or update it if the conda installation location or GCC version changes.

For runtime OpenMP affinity, set `OMP_PROC_BIND=spread` and `OMP_PLACES=threads` outside unit tests. For unit tests, `OMP_PROC_BIND=false` is usually appropriate.

## Coding style

Naming, formatting, and comments follow the upstream Cabana conventions. Cabana's `.clang-format` is copied to the project root; run `clang-format -i` on new or edited sources.

- Naming: types and template parameters `CamelCase` (e.g. `Field`, `NumDim`); functions and methods `lowerCamelCase` (e.g. `fillGhosts()`, `indexSpace()`); member variables `_leading_snake_case`; local variables `snake_case`; `static constexpr` members lowercase snake (e.g. `num_space_dim`); macros and include guards `UPPER_SNAKE` with `#endif // end GUARD` trailing comment.
- Names describe the domain object, not the implementation technique: file names and code identifiers must never use purely technical computer-science terms such as `workspace`, `manager`, `helper`, `util`, or `buffer` (e.g. face-centered flux storage is `face_flux.hpp` / `FaceFlux`, never `flux_workspace.hpp` / `FaceFluxWorkspace`). Name things after what they represent physically or mathematically; the reuse/lifetime aspect is documentation, not identity. The CRTP `_impl` function suffix (e.g. `ncons_impl`, `impl_face`) is exempt - it is an established idiomatic hook name, not a domain object.
- Do not use anonymous namespaces. Give file-local implementation namespaces explicit names (for example `utility` for internal implementation details) and close them with matching namespace comments.

- Module granularity: avoid over-modularization and file-count inflation. Split files only when the module owns an independently meaningful implementation or test surface; small composition logic should be expanded directly at the existing call-site module (for example `src/equation/rhs.hpp`) rather than wrapped in one-function files.
- Formatting: Allman braces, 4-space indent, spaces inside parentheses `foo( arg )`, west const, left pointer alignment, constructor initializer lists break before the comma (`\n    : _a( x )\n    , _b( y )`).
- Comments: Doxygen `/*! ... */` blocks using `\brief`/`\tparam`/`\param`/`\code`; `//!` one-liners for members; `//---------------------------------------------------------------------------//` section separators; each header starts with a `\file` + `\brief` block. Do not use `//! \name`/`@{ ... @}` member groups - Cabana does not use them.

## Testing

Unit tests mirror the module structure of `src/`: every module gets its own subdirectory under `test/` (e.g. `test/model/`, `test/hydro/`), never a flat pile of files in `test/` itself. Test files are named `test_<unit>.cpp` after the class or header they cover. Catch2 is the framework; link `Catch2::Catch2WithMain` instead of writing a custom main.

When running `heliosk_tests` under MPI (`mpiexec -np ...`), always pass `--order decl`: Catch2 v3 defaults to per-rank randomized test order, which mismatches collective MPI calls across ranks. On CUDA + OpenMPI/UCX clusters, run with `OMPI_MCA_pml=ucx OMPI_MCA_osc=ucx`; on PCIe `NODE`-topology multi-GPU nodes without NVLink where UCX `cuda_ipc` P2P rendezvous corrupts messages >= 16 KB to zeros, also set `UCX_RNDV_THRESH=inf` (or `UCX_RNDV_SCHEME=am`).
