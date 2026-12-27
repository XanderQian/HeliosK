#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERN_DIR="${ROOT_DIR}/extern_libs"
DOWNLOAD_DIR="${EXTERN_DIR}/downloads"
SOURCE_DIR="${EXTERN_DIR}/src"
BUILD_DIR="${EXTERN_DIR}/build"
INSTALL_DIR="${EXTERN_DIR}/install"

KOKKOS_REPO="https://github.com/kokkos/kokkos.git"
KOKKOS_BRANCH="${KOKKOS_BRANCH:-develop}"
KOKKOS_SOURCE="${SOURCE_DIR}/kokkos"

CABANA_SOURCE="${SOURCE_DIR}/Cabana"

INDICATORS_REPO="https://github.com/p-ranav/indicators.git"
INDICATORS_BRANCH="${INDICATORS_BRANCH:-master}"
INDICATORS_SOURCE="${SOURCE_DIR}/indicators"

YAML_VERSION="0.9.0"
YAML_ARCHIVE="yaml-cpp-${YAML_VERSION}.tar.gz"
YAML_URL="https://github.com/jbeder/yaml-cpp/archive/refs/tags/yaml-cpp-${YAML_VERSION}.tar.gz"
YAML_SHA256="25cb043240f828a8c51beb830569634bc7ac603978e0f69d6b63558dadefd49a"
YAML_SOURCE="${SOURCE_DIR}/yaml-cpp-yaml-cpp-${YAML_VERSION}"

SILO_VERSION="4.12.1"
SILO_ARCHIVE="Silo-${SILO_VERSION}.tar.xz"
SILO_URL="https://github.com/LLNL/Silo/releases/download/${SILO_VERSION}/${SILO_ARCHIVE}"
SILO_SHA256="9fdf81303b8dc7fab941e365f4156fe48d0bb036cdfdcb59a7c2d218771576b6"
SILO_SOURCE="${SOURCE_DIR}/Silo-${SILO_VERSION}"

HYPRE_VERSION="3.2.0"
HYPRE_ARCHIVE="hypre-${HYPRE_VERSION}.tar.gz"
HYPRE_URL="https://github.com/hypre-space/hypre/archive/refs/tags/v${HYPRE_VERSION}.tar.gz"
HYPRE_SHA256="5273205a310fb6aa3ae506ce216760fb67b30e02024874f3cdb8b811e4801de7"
HYPRE_SOURCE="${SOURCE_DIR}/hypre-${HYPRE_VERSION}"

BUILD_TYPE="${BUILD_TYPE:-Release}"
JOBS="${JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)}"
KOKKOS_ARCH="${KOKKOS_ARCH:-NATIVE}"
KOKKOS_OPENMP="${KOKKOS_OPENMP:-ON}"
GENERATOR="${CMAKE_GENERATOR:-Ninja}"

mkdir -p "${DOWNLOAD_DIR}" "${SOURCE_DIR}" "${BUILD_DIR}" "${INSTALL_DIR}"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CMAKE_PREFIX_PATH="${CONDA_PREFIX}"
  export PKG_CONFIG_PATH="${CONDA_PREFIX}/lib/pkgconfig:${CONDA_PREFIX}/share/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
fi

need_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command '$1' was not found in PATH" >&2
    echo "hint: run 'conda activate hpc' before building external libraries" >&2
    exit 1
  fi
}

clone_or_update() {
  local repo="$1"
  local branch="$2"
  local directory="$3"

  if [[ ! -d "${directory}/.git" ]]; then
    if [[ -e "${directory}" ]]; then
      echo "error: ${directory} exists but is not a git clone" >&2
      exit 1
    fi
    echo "==> cloning ${repo} (${branch})"
    git clone --depth 1 --branch "${branch}" "${repo}" "${directory}"
  else
    if [[ "${KOKKOS_UPDATE:-1}" == "0" ]]; then
      echo "==> keeping existing ${directory##*/} checkout (KOKKOS_UPDATE=0)"
    else
      echo "==> updating ${directory##*/} from ${branch}"
      git -C "${directory}" fetch --depth 1 origin "${branch}"
      git -C "${directory}" checkout "${branch}"
      git -C "${directory}" merge --ff-only "origin/${branch}"
    fi
  fi
}

download_if_missing() {
  local url="$1"
  local output="$2"
  if [[ ! -f "${output}" ]]; then
    echo "==> downloading ${output##*/}"
    curl -fL --retry 3 -o "${output}" "${url}"
  fi
}

verify_sha256() {
  local file="$1"
  local expected="$2"
  echo "==> verifying ${file##*/}"
  printf '%s  %s\n' "${expected}" "${file}" | sha256sum -c -
}

extract_if_missing() {
  local archive="$1"
  local expected_dir="$2"
  if [[ ! -d "${expected_dir}" ]]; then
    echo "==> extracting ${archive##*/}"
    tar -xf "${archive}" -C "${SOURCE_DIR}"
  fi
}

# HYPRE has separate host and device builds. For Volta, use
# CUDAARCHS=70 ./scripts/build_extern_libs.sh hypre-cuda
build_hypre() {
  local variant="$1" cuda=OFF
  local -a cuda_options=()
  if [[ "${variant}" == "hypre-cuda" ]]; then
    cuda=ON
    if [[ -n "${CUDAARCHS:-}" ]]; then
      cuda_options+=("-DCMAKE_CUDA_ARCHITECTURES=${CUDAARCHS}")
    fi
  fi
  need_command mpicc
  download_if_missing "${HYPRE_URL}" "${DOWNLOAD_DIR}/${HYPRE_ARCHIVE}"
  verify_sha256 "${DOWNLOAD_DIR}/${HYPRE_ARCHIVE}" "${HYPRE_SHA256}"
  extract_if_missing "${DOWNLOAD_DIR}/${HYPRE_ARCHIVE}" "${HYPRE_SOURCE}"

  echo "==> configuring HYPRE ${HYPRE_VERSION} (MPI, CUDA=${cuda})"
  cmake -S "${HYPRE_SOURCE}/src" -B "${BUILD_DIR}/${variant}" -G "${GENERATOR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/${variant}" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DBUILD_SHARED_LIBS=ON \
    -DMPI_C_COMPILER="$(command -v mpicc)" \
    -DHYPRE_ENABLE_MPI=ON \
    -DHYPRE_ENABLE_CUDA="${cuda}" \
    -DHYPRE_ENABLE_UMPIRE=OFF \
    -DHYPRE_ENABLE_OPENMP=OFF \
    -DHYPRE_ENABLE_FORTRAN=OFF \
    -DHYPRE_BUILD_EXAMPLES=OFF \
    -DHYPRE_BUILD_TESTS=OFF \
    "${cuda_options[@]}"
  echo "==> building and installing ${variant}"
  cmake --build "${BUILD_DIR}/${variant}" --parallel "${JOBS}"
  cmake --install "${BUILD_DIR}/${variant}"
}

need_command cmake
if [[ "${GENERATOR}" == "Ninja" ]]; then
  need_command ninja
fi
need_command curl
need_command sha256sum
if [[ "${1:-}" == "hypre-cpu" || "${1:-}" == "hypre-cuda" ]]; then
  build_hypre "$1"
  exit 0
fi
need_command git

if [[ "${1:-}" == "clean" ]]; then
  echo "==> removing external-library build trees"
  rm -rf "${BUILD_DIR}/kokkos" "${BUILD_DIR}/yaml-cpp" "${BUILD_DIR}/silo" "${BUILD_DIR}/cabana" "${BUILD_DIR}/indicators" \
         "${INSTALL_DIR}/kokkos" "${INSTALL_DIR}/yaml-cpp" "${INSTALL_DIR}/silo" "${INSTALL_DIR}/cabana" "${INSTALL_DIR}/indicators" \
         "${BUILD_DIR}/hypre-cpu" "${INSTALL_DIR}/hypre-cpu"
fi

clone_or_update "${KOKKOS_REPO}" "${KOKKOS_BRANCH}" "${KOKKOS_SOURCE}"
if [[ ! -f "${CABANA_SOURCE}/CMakeLists.txt" ]]; then
  echo "error: vendored Cabana source not found at ${CABANA_SOURCE}" >&2
  exit 1
fi
clone_or_update "${INDICATORS_REPO}" "${INDICATORS_BRANCH}" "${INDICATORS_SOURCE}"
download_if_missing "${YAML_URL}" "${DOWNLOAD_DIR}/${YAML_ARCHIVE}"
verify_sha256 "${DOWNLOAD_DIR}/${YAML_ARCHIVE}" "${YAML_SHA256}"
extract_if_missing "${DOWNLOAD_DIR}/${YAML_ARCHIVE}" "${YAML_SOURCE}"
download_if_missing "${SILO_URL}" "${DOWNLOAD_DIR}/${SILO_ARCHIVE}"
verify_sha256 "${DOWNLOAD_DIR}/${SILO_ARCHIVE}" "${SILO_SHA256}"
extract_if_missing "${DOWNLOAD_DIR}/${SILO_ARCHIVE}" "${SILO_SOURCE}"

kokkos_arch_arg=""
if [[ "${KOKKOS_ARCH}" != "NONE" ]]; then
  kokkos_arch_arg="-DKokkos_ARCH_${KOKKOS_ARCH}=ON"
fi

echo "==> configuring Kokkos ${KOKKOS_BRANCH} (Serial, OpenMP=${KOKKOS_OPENMP}, arch=${KOKKOS_ARCH})"
cmake -S "${KOKKOS_SOURCE}" -B "${BUILD_DIR}/kokkos" -G "${GENERATOR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/kokkos" \
  -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ENABLE_OPENMP="${KOKKOS_OPENMP}" \
  -DKokkos_ENABLE_CUDA=OFF \
  -DKokkos_ENABLE_TESTS=OFF \
  -DKokkos_ENABLE_BENCHMARKS=OFF \
  -DKokkos_ENABLE_EXAMPLES=OFF \
  ${kokkos_arch_arg:+"${kokkos_arch_arg}"}

echo "==> building and installing Kokkos"
cmake --build "${BUILD_DIR}/kokkos" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/kokkos"

echo "==> configuring yaml-cpp ${YAML_VERSION}"
cmake -S "${YAML_SOURCE}" -B "${BUILD_DIR}/yaml-cpp" -G "${GENERATOR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/yaml-cpp" \
  -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DYAML_BUILD_SHARED_LIBS=OFF \
  -DYAML_ENABLE_PIC=ON \
  -DYAML_CPP_BUILD_TESTS=OFF \
  -DYAML_CPP_BUILD_TOOLS=OFF \
  -DYAML_CPP_BUILD_CONTRIB=OFF \
  -DYAML_CPP_INSTALL=ON

echo "==> building and installing yaml-cpp"
cmake --build "${BUILD_DIR}/yaml-cpp" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/yaml-cpp"

echo "==> configuring Silo ${SILO_VERSION} (static PDB driver)"
cmake -S "${SILO_SOURCE}" -B "${BUILD_DIR}/silo" -G "${GENERATOR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/silo" \
  -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DSILO_ENABLE_SHARED=OFF \
  -DSILO_ENABLE_FORTRAN=OFF \
  -DSILO_ENABLE_HDF5=OFF \
  -DSILO_ENABLE_BROWSER=OFF \
  -DSILO_ENABLE_SILOCK=OFF \
  -DSILO_ENABLE_SILEX=OFF \
  -DSILO_ENABLE_PYTHON_MODULE=OFF \
  -DBUILD_TESTING=OFF

echo "==> building and installing Silo"
cmake --build "${BUILD_DIR}/silo" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/silo"

# HeliosK selects HYPRE per solver backend. Cabana's optional discovery
# would otherwise bind every model to the first installation it finds.
echo "==> configuring vendored Cabana"
cmake -S "${CABANA_SOURCE}" -B "${BUILD_DIR}/cabana" -G "${GENERATOR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/cabana" \
  -DCMAKE_PREFIX_PATH="${INSTALL_DIR}/kokkos;${CONDA_PREFIX:-}" \
  -DCabana_REQUIRE_SERIAL=ON \
  -DCabana_REQUIRE_OPENMP="${KOKKOS_OPENMP}" \
  -DCabana_REQUIRE_MPI=ON \
  -DCabana_REQUIRE_ALL=OFF \
  -DCabana_REQUIRE_HYPRE=OFF \
  -DCMAKE_DISABLE_FIND_PACKAGE_HYPRE=ON \
  -DCabana_REQUIRE_HEFFTE=OFF \
  -DCabana_REQUIRE_SILO=OFF \
  -DCabana_REQUIRE_HDF5=OFF \
  -DCabana_ENABLE_GRID=ON \
  -DCabana_ENABLE_TESTING=OFF \
  -DCabana_ENABLE_EXAMPLES=OFF \
  -DCabana_ENABLE_PERFORMANCE_TESTING=OFF

echo "==> building and installing Cabana"
cmake --build "${BUILD_DIR}/cabana" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/cabana"

build_hypre hypre-cpu

echo "==> configuring indicators ${INDICATORS_BRANCH}"
cmake -S "${INDICATORS_SOURCE}" -B "${BUILD_DIR}/indicators" -G "${GENERATOR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}/indicators" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DINDICATORS_BUILD_TESTS=OFF \
  -DINDICATORS_SAMPLES=OFF \
  -DINDICATORS_DEMO=OFF

echo "==> building and installing indicators"
cmake --build "${BUILD_DIR}/indicators" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}/indicators"

echo "==> external libraries installed"
echo "    Kokkos:     ${INSTALL_DIR}/kokkos ($(git -C "${KOKKOS_SOURCE}" rev-parse --short=12 HEAD))"
echo "    yaml-cpp:   ${INSTALL_DIR}/yaml-cpp"
echo "    Silo:       ${INSTALL_DIR}/silo (${SILO_VERSION})"
echo "    Cabana:     ${INSTALL_DIR}/cabana (vendored in-tree)"
echo "    HYPRE:      ${INSTALL_DIR}/hypre-cpu (${HYPRE_VERSION})"
echo "    indicators: ${INSTALL_DIR}/indicators ($(git -C "${INDICATORS_SOURCE}" rev-parse --short=12 HEAD))"
