#!/bin/bash

# fail on error
set -e
# Quiet by default: Meson and Ninja output goes to a log in the build directory and is shown
# only if a step fails. JVECTOR_NATIVE_BUILD_VERBOSE=1 prints everything, including each command.
VERBOSE="${JVECTOR_NATIVE_BUILD_VERBOSE:-}"
if [ -n "${VERBOSE}" ]; then set -x; fi

# Prints a status line only in verbose mode.
info() {
  if [ -n "${VERBOSE}" ]; then printf "$@"; fi
}

# A library's progress lines: the start line only for a first (unconfigured) build, which is the slow
# case, and the finish line only when Ninja rebuilt something, so an up-to-date build prints nothing.
# Usage: announce_start <build-dir> <what> <how-long>; report_built <compile-log> <file> <start-seconds>
announce_start() {
  if [[ ! -f "$1/meson-private/coredata.dat" ]]; then
    echo "jvector-native: building $2 (the first build can take $3)"
  fi
}
report_built() {
  if [ -z "${VERBOSE}" ] && grep -q "ninja: no work to do" "$1" 2>/dev/null; then return; fi
  echo "jvector-native: built $2 in $((SECONDS - $3)) s"
}

# Configures <build-dir> only when it is new or its setup arguments changed. Reconfiguring an
# unchanged build regenerates the oneDNN CMake subproject and forces a relink on every build;
# meson compile still regenerates by itself when a meson.build file changes.
# Usage: setup_if_needed <build-dir> <source-dir> <meson setup options...>
setup_if_needed() {
  local build_dir="$1" source_dir="$2"; shift 2
  local stamp="${build_dir}.setup-args" wanted="${source_dir} $*"
  if [[ -f "${build_dir}/meson-private/coredata.dat" ]]; then
    if [[ -f "${stamp}" && "$(cat "${stamp}")" == "${wanted}" ]]; then return; fi
    set -- --reconfigure "$@"
  fi
  run_step "${build_dir}.setup.log" meson setup "${build_dir}" "${source_dir}" "$@"
  printf '%s' "${wanted}" > "${stamp}"
}

# Runs a build step. Quiet mode keeps its output in <log> and prints the log's end on failure.
# Usage: run_step <log> <command...>
run_step() {
  local log="$1"; shift
  if [ -n "${VERBOSE}" ]; then "$@"; return; fi
  mkdir -p "$(dirname "${log}")"
  if ! "$@" > "${log}" 2>&1; then
    echo "ERROR: native build step failed: $*" >&2
    tail -n 60 "${log}" >&2
    echo "Full log: ${log} (rerun with JVECTOR_NATIVE_BUILD_VERBOSE=1 to print everything)" >&2
    exit 1
  fi
}

# Copyright DataStax, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ---------------------------------------------------------------------------
# Path anchors — all derived from the git repository root so the script works
# regardless of the working directory it is invoked from (Maven sets
# workingDirectory to the src directory, but developers may run it from
# anywhere inside the repo).
# ---------------------------------------------------------------------------
REPO_ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
NATIVE_DIR="${REPO_ROOT}/jvector-native/src/main/native"
# Separate Meson project for the optional oneDNN add-on (libjvector_ash_fp16).
ONEDNN_DIR="${REPO_ROOT}/jvector-native/src/main/onednn"
MODULE_ROOT="${REPO_ROOT}/jvector-native"
# Drop the .so files into target/meson-build/ so that mvn clean removes them
# along with every other build artefact, and Maven's resource plugin picks them
# up from there instead of from src/main/resources/.
RESOURCES_DIR="${MODULE_ROOT}/target/meson-build"

if [ "$1" == "--auto-install-deps" ] ; then AUTO_INSTALL_DEPS=true ; shift ; fi
info "AUTO_INSTALL_DEPS=%s\n" "${AUTO_INSTALL_DEPS}"

# Accept buildtype parameter (default: release)
BUILDTYPE="${1:-release}"
if [ "$BUILDTYPE" != "release" ] && [ "$BUILDTYPE" != "debug" ] && [ "$BUILDTYPE" != "debugoptimized" ]; then
  echo "WARNING: Invalid buildtype '$BUILDTYPE'. Using 'release' instead."
  echo "         Valid values: release, debug, debugoptimized"
  BUILDTYPE="release"
fi
info "BUILDTYPE=%s\n" "${BUILDTYPE}"

# Accept crossarch flag (default: false).
# When true, builds both the native arch library AND cross-compiles for the other arch.
#   On x86_64: builds libjvector-x86_64.so  + cross-compiles libjvector-aarch64.so
#   On aarch64: builds libjvector-aarch64.so + cross-compiles libjvector-x86_64.so
CROSSARCH="${2:-false}"
info "CROSSARCH=%s\n" "${CROSSARCH}"

# Optional oneDNN add-on for FP32 encoding batches and FP16/INT8 queries, built
# from its own Meson project; libjvector stays independent. Off by default because
# building oneDNN takes minutes; CI and release builds pass true.
ONEDNN="${3:-false}"
case "${ONEDNN}" in
  true|false) ;;
  *) echo "ERROR: oneDNN flag must be true or false."; exit 1 ;;
esac

# Cross-compile the Windows x86_64 DLL as well (default: false). Linux x86_64 hosts only;
# uses the llvm-mingw toolchain (see install_llvm_mingw.sh). The release profile passes true.
WINDOWS="${4:-false}"
case "${WINDOWS}" in
  true|false) ;;
  *) echo "ERROR: windows flag must be true or false."; exit 1 ;;
esac
info "WINDOWS=%s\n" "${WINDOWS}"

mkdir -p "${RESOURCES_DIR}"
# target/meson-build/ is under target/, which IS cleaned by mvn clean.
# src/main/resources/ is intentionally NOT written to any more.

# Meson fetches Google Highway at the revision pinned in
# ${NATIVE_DIR}/subprojects/highway.wrap on first setup.

# ---------------------------------------------------------------------------
# Detect the host operating system and CPU architecture.
#   HOST_OS   : linux | windows           (windows = Git Bash / MSYS2 / Cygwin)
#   HOST_ARCH : x86_64 | aarch64
# Supported platforms: linux x86_64, linux aarch64, windows x86_64.
# ---------------------------------------------------------------------------
case "$(uname -s)" in
  Linux*)               HOST_OS="linux" ;;
  MINGW*|MSYS*|CYGWIN*) HOST_OS="windows" ;;
  *) echo "ERROR: Unsupported operating system '$(uname -s)'. Supported: Linux, Windows." ; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64|amd64)  HOST_ARCH="x86_64" ;;
  aarch64|arm64) HOST_ARCH="aarch64" ;;
  *) echo "ERROR: Unsupported host architecture '$(uname -m)'. Supported: x86_64, aarch64." ; exit 1 ;;
esac
info "HOST_OS=%s\nHOST_ARCH=%s\n" "${HOST_OS}" "${HOST_ARCH}"

case "${HOST_OS}-${HOST_ARCH}" in
  linux-x86_64|linux-aarch64|windows-x86_64) ;;
  *) echo "ERROR: ${HOST_OS} on ${HOST_ARCH} is not supported. Supported: linux x86_64/aarch64, windows x86_64." ; exit 1 ;;
esac

# The oneDNN add-on (libjvector_ash_fp16) is built and bundled for Linux only.
if [ "${HOST_OS}" != "linux" ] && [ "${ONEDNN}" == "true" ]; then
  echo "WARNING: the oneDNN add-on is only built on Linux; skipping it on ${HOST_OS}."
  ONEDNN=false
fi

# On a Windows host the native build already produces the DLL; elsewhere the Windows
# cross-compile needs an x86_64 Linux host (llvm-mingw ships x86_64 Linux binaries).
if [ "${WINDOWS}" == "true" ]; then
  if [ "${HOST_OS}" == "windows" ]; then
    WINDOWS=false
  elif [ "${HOST_OS}-${HOST_ARCH}" != "linux-x86_64" ]; then
    echo "ERROR: the Windows DLL can only be cross-compiled on a Linux x86_64 host." ; exit 1
  fi
fi

# Name under which the library is bundled in the jar. This must match
# LibraryLoader.resourceNameFor() in the Java sources, and the includes in the pom.
# Usage: bundled_name <os> <arch>
bundled_name() {
  case "$1" in
    linux)   echo "libjvector-$2.so" ;;
    windows) echo "jvector-windows-$2.dll" ;;
  esac
}

# Desired minimum GCC version: the x86_64 build targets Sapphire Rapids, and Highway's
# HWY_AVX3_SPR target needs GCC 12 or newer (third_party/highway/hwy/detect_targets.h)
MIN_GCC_VERSION=11
if [ "${HOST_ARCH}" == "x86_64" ]; then
  MIN_GCC_VERSION=12
fi

# Where to get missing tools on platforms other than Ubuntu.
case "${HOST_OS}" in
  windows) OTHER_OS_HINT="pip install meson ninja (and install LLVM/clang, e.g. 'choco install llvm')" ;;
  *)       OTHER_OS_HINT="" ;;
esac

# Ensures $1 (a command) is available. If not and AUTO_INSTALL_DEPS=true, runs
# the Ubuntu apt/pip install given in $2; otherwise prints $2 as a hint and exits.
# On Windows nothing is installed automatically; the hint above is printed.
# Usage: require_cmd <cmd> <ubuntu-install-cmd>
require_cmd() {
  local cmd="$1" ubuntu_install="$2"
  if command -v "${cmd}" &> /dev/null; then return; fi
  if [ "${HOST_OS}" != "linux" ]; then
    printf "'%s' is not installed. To install it, run: %s\n" "${cmd}" "${OTHER_OS_HINT}" ; exit 2
  fi
  if [ "${AUTO_INSTALL_DEPS}" == "true" ]; then
    LSB_RELEASE=$(lsb_release --id --short)
    printf "LSB_RELEASE=%s\n" "${LSB_RELEASE}"
    if [ "${LSB_RELEASE}" == "Ubuntu" ]; then
      eval "sudo apt-get update && ${ubuntu_install}"
    else
      printf "distribution %s needs a '%s' install command in %s\n" "${LSB_RELEASE}" "${cmd}" "${0}" ; exit 2
    fi
  else
    printf "'%s' is not installed. To install it, run: %s\n" "${cmd}" "${ubuntu_install}" ; exit 2
  fi
}

# Puts the llvm-mingw cross compiler on PATH: one already on PATH wins, then the pinned
# copy install_llvm_mingw.sh keeps in its default location. With --auto-install-deps a
# missing toolchain is downloaded there; otherwise the script stops with instructions.
LLVM_MINGW_CXX="x86_64-w64-mingw32-clang++"
require_llvm_mingw() {
  if command -v "${LLVM_MINGW_CXX}" &> /dev/null; then return; fi
  local installer="${NATIVE_DIR}/src/install_llvm_mingw.sh"
  local bin_dir
  bin_dir="$(bash "${installer}" --print-bin-dir)"
  if [[ ! -x "${bin_dir}/${LLVM_MINGW_CXX}" && "${AUTO_INSTALL_DEPS}" == "true" ]]; then
    bash "${installer}"
  fi
  if [[ ! -x "${bin_dir}/${LLVM_MINGW_CXX}" ]]; then
    echo "ERROR: the llvm-mingw cross compiler (${LLVM_MINGW_CXX}) is needed to build the Windows DLL."
    echo "       Install the pinned version with:  bash ${installer}"
    echo "       or put an llvm-mingw bin directory on PATH."
    exit 2
  fi
  export PATH="${bin_dir}:${PATH}"
}

require_cmd meson  "sudo apt-get install -y meson"
require_cmd ninja  "sudo apt-get install -y ninja-build"
if [[ "${ONEDNN}" == "true" ]]; then
  require_cmd cmake "sudo apt-get install -y cmake"
fi

# ---------------------------------------------------------------------------
# build_native <os> <arch>
#   Compiles the library for <os>/<arch>: a native build when that is the host,
#   otherwise a cross-compile (Linux hosts only) via the bundled cross file:
#     linux   x86_64 <-> aarch64  GNU cross toolchains
#     windows x86_64              llvm-mingw (clang, MinGW ABI), from Linux x86_64
#   Output: RESOURCES_DIR/<bundled_name os arch>
#           (libjvector-<arch>.so or jvector-windows-<arch>.dll)
# ---------------------------------------------------------------------------
build_native() {
  local OS="$1" ARCH="$2"
  local BUILD_DIR="${MODULE_ROOT}/target/meson-build-${ARCH}"
  if [ "${OS}" != "linux" ]; then BUILD_DIR="${MODULE_ROOT}/target/meson-build-${OS}-${ARCH}"; fi
  local OUT_LIB="${RESOURCES_DIR}/$(bundled_name "${OS}" "${ARCH}")"

  rm -rf "${OUT_LIB}"

  # Configured builds are reused, so repeated Maven phases keep incremental native outputs.
  local cross_options=()

  if [ "${OS}-${ARCH}" == "${HOST_OS}-${HOST_ARCH}" ]; then
    # ---- Native build ------------------------------------------------------
    case "${HOST_OS}" in
      linux)
        # meson compiles with $CXX when it is set, so check that compiler
        CXX_CMD="${CXX:-g++}"
        require_cmd "${CXX_CMD}" "sudo apt-get install -y g++"

        CURRENT_GPP_VERSION=$(${CXX_CMD} -dumpfullversion -dumpversion)
        if [ "$(printf '%s\n' "$MIN_GCC_VERSION" "$CURRENT_GPP_VERSION" | sort -V | head -n1)" != "$MIN_GCC_VERSION" ]; then
          echo "ERROR: ${CXX_CMD} version $CURRENT_GPP_VERSION is too old. Please upgrade to g++ $MIN_GCC_VERSION or newer, or set CXX to one."
          exit 1
        fi
        ;;
      windows)
        # Use clang (not MSVC): the ISA variants rely on GCC-style -march flags and
        # Highway's AVX-512 targets, which MSVC's cl.exe does not support. clang targets
        # the MSVC ABI and links with the MSVC linker or lld, so a Visual Studio build
        # environment (vcvars / "x64 Native Tools" prompt) must be active.
        export CXX="${CXX:-clang++}"
        export CC="${CC:-clang}"
        export CXX_LD="${CXX_LD:-lld}"
        require_cmd "${CXX}" ""
        if [ -z "${LIB:-}" ]; then
          echo "WARNING: the LIB environment variable is unset; the Visual Studio build environment"
          echo "         does not appear to be active, so linking will likely fail. Run from an"
          echo "         'x64 Native Tools Command Prompt' or use ilammy/msvc-dev-cmd in CI."
        fi
        ;;
    esac

  else
    # ---- Cross-compile build -----------------------------------------------
    if [ "${HOST_OS}" != "linux" ]; then
      echo "ERROR: cross-compilation is only supported on Linux." ; exit 1
    fi
    if [ "${OS}-${ARCH}" == "linux-aarch64" ]; then
      require_cmd aarch64-linux-gnu-g++ "sudo apt-get install -y g++-aarch64-linux-gnu"
      CROSS_FILE="${NATIVE_DIR}/aarch64-cross.ini"
    elif [ "${OS}-${ARCH}" == "linux-x86_64" ]; then
      require_cmd x86_64-linux-gnu-g++ "sudo apt-get install -y g++-x86-64-linux-gnu"
      CROSS_FILE="${NATIVE_DIR}/x86_64-cross.ini"
    elif [ "${OS}-${ARCH}" == "windows-x86_64" ]; then
      # Not MinGW-w64 GCC: it cannot realign the stack past 16 bytes on Windows (GCC bug
      # 54412), so spilled AVX2/AVX-512 registers can fault. clang realigns correctly.
      require_llvm_mingw
      CROSS_FILE="${NATIVE_DIR}/x86_64-windows-cross.ini"
    else
      echo "ERROR: No cross-compile support for ${OS} ${ARCH}." ; exit 1
    fi
    cross_options=(--cross-file "${CROSS_FILE}")
  fi

  announce_start "${BUILD_DIR}" "the native library for ${OS} ${ARCH}" "a few minutes"
  local started=${SECONDS}
  # Only the library is needed here: no gtest program or benchmarks (see meson_options.txt).
  setup_if_needed "${BUILD_DIR}" "${NATIVE_DIR}" "${cross_options[@]}" --buildtype="${BUILDTYPE}" \
      -Dtests=false -Dbenchmarks=false
  run_step "${BUILD_DIR}.compile.log" meson compile -C "${BUILD_DIR}"

  # Locate the real (non-symlink) shared library produced by meson:
  #   Linux:   the versioned file, e.g. libjvector.so.0.1.0 (symlinks point to it)
  #   Windows: Meson appends the major version, as jvector-0.dll (clang, MSVC ABI)
  #            or libjvector-0.dll (llvm-mingw)
  case "${OS}" in
    linux)   LIB_PATTERN='libjvector.so.*' ;;
    windows) LIB_PATTERN='*jvector*.dll' ;;
  esac
  SOFILE=$(find "${BUILD_DIR}" -maxdepth 1 -name "${LIB_PATTERN}" -type f | head -1)
  if [ -z "${SOFILE}" ]; then
    echo "ERROR: no file matching '${LIB_PATTERN}' found in ${BUILD_DIR} after the ${OS} ${ARCH} build."
    exit 1
  fi
  cp "${SOFILE}" "${OUT_LIB}"
  report_built "${BUILD_DIR}.compile.log" "$(basename "${OUT_LIB}")" "${started}"

  # The oneDNN add-on is Linux-only.
  if [ "${OS}" != "linux" ]; then return; fi
  local FP16_OUT="${RESOURCES_DIR}/libjvector_ash_fp16-${ARCH}.so"
  if [ "${ONEDNN}" == "true" ]; then
    local ONEDNN_BUILD_DIR="${MODULE_ROOT}/target/meson-build-onednn-${ARCH}"
    announce_start "${ONEDNN_BUILD_DIR}" "the oneDNN add-on for ${ARCH}" "several minutes"
    started=${SECONDS}
    setup_if_needed "${ONEDNN_BUILD_DIR}" "${ONEDNN_DIR}" "${cross_options[@]}" --buildtype="${BUILDTYPE}" \
        -Dtests=false
    run_step "${ONEDNN_BUILD_DIR}.compile.log" meson compile -C "${ONEDNN_BUILD_DIR}"
    cp "${ONEDNN_BUILD_DIR}/libjvector_ash_fp16.so" "${FP16_OUT}"
    report_built "${ONEDNN_BUILD_DIR}.compile.log" "$(basename "${FP16_OUT}")" "${started}"
    # License texts travel with the optional static dependency in either jar.
    cp "${ONEDNN_DIR}/subprojects/onednn/LICENSE" "${RESOURCES_DIR}/oneDNN-LICENSE.txt"
    cp "${ONEDNN_DIR}/subprojects/onednn/THIRD-PARTY-PROGRAMS" "${RESOURCES_DIR}/oneDNN-THIRD-PARTY.txt"
  else
    # A later build without the add-on must not package a stale enabled build.
    rm -f "${FP16_OUT}"
  fi
}

# ---------------------------------------------------------------------------
# Determine which archs to build.
# ---------------------------------------------------------------------------
if [ "${HOST_ARCH}" == "x86_64" ]; then
  OTHER_ARCH="aarch64"
elif [ "${HOST_ARCH}" == "aarch64" ]; then
  OTHER_ARCH="x86_64"
else
  echo "ERROR: Unsupported host architecture '${HOST_ARCH}'. Supported: x86_64, aarch64."
  exit 1
fi

if [ "${ONEDNN}" == "false" ]; then
  # Maven copies resources without removing old files from target/classes.
  # Remove only this optional component from both resource locations.
  for resource_dir in "${RESOURCES_DIR}" "${MODULE_ROOT}/target/classes"; do
    rm -f "${resource_dir}"/libjvector_ash_fp16-*.so \
          "${resource_dir}/oneDNN-LICENSE.txt" "${resource_dir}/oneDNN-THIRD-PARTY.txt"
  done
fi

if [ "${HOST_OS}" == "linux" ] && [ "${WINDOWS}" == "false" ]; then
  # Likewise, a Linux build without the Windows cross-compile must not package a stale DLL.
  for resource_dir in "${RESOURCES_DIR}" "${MODULE_ROOT}/target/classes"; do
    rm -f "${resource_dir}"/jvector-windows-*.dll
  done
fi

# Always build the native arch.
build_native "${HOST_OS}" "${HOST_ARCH}"

# Optionally cross-compile the other arch.
if [ "${CROSSARCH}" == "true" ]; then
  if [ "${HOST_OS}" == "linux" ]; then
    build_native linux "${OTHER_ARCH}"
  else
    echo "WARNING: crossarch is only supported on Linux; ignoring it on ${HOST_OS}."
  fi
fi

# Optionally cross-compile the Windows DLL.
if [ "${WINDOWS}" == "true" ]; then
  build_native windows x86_64
fi
