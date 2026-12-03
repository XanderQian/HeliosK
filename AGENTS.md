# HeliosK project notes

## Environment

Use the conda `hpc` environment for all builds and tests:

```bash
conda activate hpc
```

The environment provides the conda-forge GCC toolchain, CMake, Ninja, OpenMPI, and Catch2. Use the conda OpenMPI in this environment; do not mix it with the system Intel MPI wrappers.

## External libraries

Kokkos (`develop`), Cabana (`master`), Silo 4.12.1 (static PDB driver + PMPIO), and yaml-cpp 0.9.0 are built by `scripts/build_extern_libs.sh` and installed below `extern_libs/install/`. Rebuild them with:

```bash
conda activate hpc
./scripts/build_extern_libs.sh
```

Kokkos is built with the SERIAL and OPENMP host backends. The default CPU architecture setting is `KOKKOS_ARCH=NATIVE`; override it when building for a different machine, for example `KOKKOS_ARCH=BDW ./scripts/build_extern_libs.sh` or `KOKKOS_ARCH=NONE ./scripts/build_extern_libs.sh`.

### Patched Cabana

The Cabana clone in `extern_libs/src/Cabana` carries a local patch (stored in `extern_libs/patches/cabana_halo_periodic_wrap.patch`, applied idempotently by `build_extern_libs.sh`):

1. **Periodic single-rank dimensions work for any width**: in a periodic dimension living on one rank (`dimNumBlock == 1`), halo send-side indices wrap modulo the owned extent, so ghost layers are exact even when the halo width exceeds the dimension's cell count (quasi-1D/2D degenerate directions).
2. **Multi-rank narrow dimensions fail loudly**: halo construction throws `std::runtime_error` if any dimension decomposed over multiple ranks has fewer owned cells per rank than the halo width (previously silent corruption). Pairwise halo exchange can never support that case, by architecture.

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
- Formatting: Allman braces, 4-space indent, spaces inside parentheses `foo( arg )`, west const, left pointer alignment, constructor initializer lists break before the comma (`\n    : _a( x )\n    , _b( y )`).
- Comments: Doxygen `/*! ... */` blocks using `\brief`/`\tparam`/`\param`/`\code`; `//!` one-liners for members; `//---------------------------------------------------------------------------//` section separators; each header starts with a `\file` + `\brief` block. Do not use `//! \name`/`@{ ... @}` member groups - Cabana does not use them.

## Testing

Unit tests mirror the module structure of `src/`: every module gets its own subdirectory under `test/` (e.g. `test/model/`, `test/hydro/`), never a flat pile of files in `test/` itself. Test files are named `test_<unit>.cpp` after the class or header they cover. Catch2 is the framework; link `Catch2::Catch2WithMain` instead of writing a custom main.
