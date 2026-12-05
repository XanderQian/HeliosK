#!/bin/bash
# CI-only: build CUDA-enabled dependency stack into extern_libs/install.
# Compile-only environment (no GPU on CI runners); nvcc targets sm_70.
set -Eeuo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERN_DIR="${ROOT_DIR}/extern_libs"
SOURCE_DIR="${EXTERN_DIR}/src"
BUILD_DIR="${EXTERN_DIR}/build-ci"
INSTALL_DIR="${EXTERN_DIR}/install"
mkdir -p "${SOURCE_DIR}" "${BUILD_DIR}" "${INSTALL_DIR}"
JOBS="$(nproc)"
export PATH=/usr/local/cuda-12.9/bin:$PATH
export NVCC_WRAPPER_DEFAULT_COMPILER=g++

clone() {
  local repo="$1" branch="$2" dir="$3"
  if [[ ! -d "${dir}/.git" ]]; then
    git clone --depth 1 --branch "${branch}" "${repo}" "${dir}"
  fi
}

clone https://github.com/kokkos/kokkos.git develop "${SOURCE_DIR}/kokkos"
clone https://github.com/arborx/ArborX.git master "${SOURCE_DIR}/ArborX"
clone https://github.com/p-ranav/indicators.git master "${SOURCE_DIR}/indicators"

if [[ ! -f "${SOURCE_DIR}/yaml.tgz" ]]; then
  curl -fL --retry 3 -o "${SOURCE_DIR}/yaml.tgz" \
    https://github.com/jbeder/yaml-cpp/archive/refs/tags/yaml-cpp-0.9.0.tar.gz
  tar -xzf "${SOURCE_DIR}/yaml.tgz" -C "${SOURCE_DIR}"
fi
if [[ ! -f "${SOURCE_DIR}/silo.tar.xz" ]]; then
  curl -fL --retry 3 -o "${SOURCE_DIR}/silo.tar.xz" \
    https://github.com/LLNL/Silo/releases/download/4.12.1/Silo-4.12.1.tar.xz
  tar -xJf "${SOURCE_DIR}/silo.tar.xz" -C "${SOURCE_DIR}"
fi
if [[ ! -f "${SOURCE_DIR}/catch2.tgz" ]]; then
  curl -fL --retry 3 -o "${SOURCE_DIR}/catch2.tgz" \
    https://github.com/catchorg/Catch2/archive/refs/tags/v3.8.1.tar.gz
  tar -xzf "${SOURCE_DIR}/catch2.tgz" -C "${SOURCE_DIR}"
fi

WRAP="${SOURCE_DIR}/kokkos/bin/nvcc_wrapper"
chmod +x "${WRAP}" || true

echo "==> kokkos (CUDA+SERIAL+OPENMP, VOLTA70)"
cmake -S "${SOURCE_DIR}/kokkos" -B "${BUILD_DIR}/kokkos" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/kokkos" \
  -DCMAKE_CXX_COMPILER="${WRAP}" \
  -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ENABLE_OPENMP=ON \
  -DKokkos_ENABLE_CUDA=ON \
  -DKokkos_ENABLE_CUDA_LAMBDA=ON \
  -DKokkos_ARCH_VOLTA70=ON \
  -DKokkos_ENABLE_TESTS=OFF -DKokkos_ENABLE_BENCHMARKS=OFF -DKokkos_ENABLE_EXAMPLES=OFF
cmake --build "${BUILD_DIR}/kokkos" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/kokkos"
echo "KOKKOS_DONE"

echo "==> yaml-cpp"
cmake -S "${SOURCE_DIR}/yaml-cpp-yaml-cpp-0.9.0" -B "${BUILD_DIR}/yaml" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/yaml-cpp" \
  -DYAML_CPP_BUILD_TESTS=OFF -DYAML_CPP_BUILD_TOOLS=OFF -DYAML_BUILD_SHARED_LIBS=OFF
cmake --build "${BUILD_DIR}/yaml" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/yaml"
echo "YAML_DONE"

echo "==> silo"
cmake -S "${SOURCE_DIR}/Silo-4.12.1" -B "${BUILD_DIR}/silo" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/silo" \
  -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DSILO_ENABLE_SHARED=OFF -DSILO_ENABLE_FORTRAN=OFF -DSILO_ENABLE_HDF5=OFF \
  -DSILO_ENABLE_BROWSER=OFF -DSILO_ENABLE_SILOCK=OFF -DSILO_ENABLE_SILEX=OFF \
  -DSILO_ENABLE_PYTHON_MODULE=OFF -DBUILD_TESTING=OFF
cmake --build "${BUILD_DIR}/silo" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/silo"
echo "SILO_DONE"

echo "==> indicators"
cmake -S "${SOURCE_DIR}/indicators" -B "${BUILD_DIR}/indicators" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/indicators" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DINDICATORS_BUILD_TESTS=OFF -DINDICATORS_SAMPLES=OFF -DINDICATORS_DEMO=OFF
cmake --build "${BUILD_DIR}/indicators" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/indicators"
echo "INDICATORS_DONE"

echo "==> vendored Cabana (CUDA)"
cmake -S "${SOURCE_DIR}/Cabana" -B "${BUILD_DIR}/cabana" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/cabana" \
  -DCMAKE_CXX_COMPILER="${WRAP}" \
  -DCMAKE_PREFIX_PATH="${INSTALL_DIR}/kokkos" \
  -DCabana_REQUIRE_SERIAL=ON -DCabana_REQUIRE_CUDA=ON -DCabana_REQUIRE_MPI=ON \
  -DCabana_REQUIRE_ARBORX=OFF -DCabana_REQUIRE_ALL=OFF -DCabana_REQUIRE_HYPRE=OFF \
  -DCabana_REQUIRE_HEFFTE=OFF -DCabana_REQUIRE_SILO=OFF -DCabana_REQUIRE_HDF5=OFF \
  -DCabana_ENABLE_GRID=ON -DCabana_ENABLE_TESTING=OFF -DCabana_ENABLE_EXAMPLES=OFF \
  -DCabana_ENABLE_PERFORMANCE_TESTING=OFF
cmake --build "${BUILD_DIR}/cabana" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/cabana"
echo "CABANA_DONE"

echo "==> ArborX (CUDA)"
cmake -S "${SOURCE_DIR}/ArborX" -B "${BUILD_DIR}/arborx" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/arborx" \
  -DCMAKE_CXX_COMPILER="${WRAP}" \
  -DCMAKE_PREFIX_PATH="${INSTALL_DIR}/kokkos" \
  -DARBORX_ENABLE_MPI=OFF -DARBORX_ENABLE_TESTS=OFF -DARBORX_ENABLE_EXAMPLES=OFF \
  -DARBORX_ENABLE_BENCHMARKS=OFF
cmake --build "${BUILD_DIR}/arborx" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/arborx"
echo "ARBORX_DONE"

echo "==> Catch2"
cmake -S "${SOURCE_DIR}/Catch2-3.8.1" -B "${BUILD_DIR}/catch2" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/catch2" \
  -DCATCH_BUILD_TESTING=OFF -DCATCH_INSTALL_DOCS=OFF -DCATCH_INSTALL_EXTRAS=OFF
cmake --build "${BUILD_DIR}/catch2" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/catch2"
echo "CATCH2_DONE"
echo "ALL_DEPS_DONE"
