#!/bin/bash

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

# Sanity-checks the three native libraries that ship inside the built
# jvector-native jar (not the loose copies under target/meson-build):
# libjvector-x86_64.so, libjvector-aarch64.so and jvector-windows-x86_64.dll.
# For each: correct architecture, acceptable dynamic dependencies, and presence
# of the expected exported symbols. All three MUST be present and pass all
# checks — this script is used in the release process, where the jar is built
# with -Prelease (which turns on -Dnative.crossarch and -Dnative.crosswindows).
# Non-fatal (warns and skips) for any check whose tool isn't available on the
# current OS (e.g. readelf/ldd on macOS). The DLL is inspected with objdump
# (GNU binutils on Linux reads PE files; so does llvm-mingw's objdump).
#
# Usage: verify_native_lib.sh [<jar>]
# Defaults: jar auto-detected from target/.

set -euo pipefail

MODULE_ROOT="$(cd "$(dirname "$0")" && pwd)"
JAR="${1:-}"

if [ -z "${JAR}" ]; then
  JAR=$(find "${MODULE_ROOT}/target" -maxdepth 1 -name 'jvector-native-*.jar' \
          ! -name '*-sources.jar' ! -name '*-javadoc.jar' | head -1)
fi

if [ -z "${JAR}" ] || [ ! -f "${JAR}" ]; then
  echo "ERROR: no jvector-native-*.jar found under ${MODULE_ROOT}/target. Run 'mvn package' first." >&2
  exit 1
fi

REQUIRED_SYMBOLS=(
  jvector_supports_abi
  jvector_simd_get_active_isa
  jvector_simd_get_max_isa_env
  dot_product_f32
  cosine_f32
  euclidean_f32
  dot_product_f32_be
  cosine_f32_be
  euclidean_f32_be
  cosine_f32_be_be
  dot_product_f32_be_be
  euclidean_f32_be_be
  dot_product_f32_x2
  cosine_f32_x2
  euclidean_f32_x2
  dot_product_f32_x2_be
  cosine_f32_x2_be
  euclidean_f32_x2_be
  add_in_place_f32
  add_scalar_in_place_f32
  sub_in_place_f32
  sub_scalar_in_place_f32
  sub_f32
  sub_scalar_f32
  scale_f32
  max_f32
  min_f32
  min_in_place_f32
  sum_f32
  assemble_and_sum_f32
  assemble_and_sum_pq_f32
  pq_code_pair_f32
  pq_decoded_cosine_similarity_f32
  calculate_partial_sums_dot_f32
  calculate_partial_sums_euclidean_f32
  calculate_partial_sums_self_magnitude_f32
  calculate_partial_sums_transposed_f32
  closest_centroids_transposed_f32
  nvq_quantize_8bit
  nvq_loss
  nvq_uniform_loss
  nvq_square_l2_distance_8bit
  nvq_dot_product_8bit
  nvq_cosine_8bit_packed
  nvq_shuffle_query_in_place_8bit
)

WORKDIR=$(mktemp -d)
trap 'rm -rf "${WORKDIR}"' EXIT

OVERALL_FAIL=0
VERIFIED=0

# Checks the Windows DLL: PE x86-64, imports only Windows system libraries, required exports.
# Sets FAIL=1 on a failed check. Usage: verify_dll <path>
verify_dll() {
  local lib="$1" objdump_cmd=""
  for candidate in objdump x86_64-w64-mingw32-objdump llvm-objdump; do
    if command -v "${candidate}" &>/dev/null && "${candidate}" -f "${lib}" &>/dev/null; then
      objdump_cmd="${candidate}"; break
    fi
  done
  if [ -z "${objdump_cmd}" ]; then
    echo "WARNING: no objdump that reads PE files is available, skipping the DLL checks." >&2
    return
  fi

  echo "-- architecture (${objdump_cmd} -f) --"
  local header
  header=$("${objdump_cmd}" -f "${lib}")
  grep -i 'file format\|architecture' <<< "${header}"
  if ! grep -qi 'x86-64' <<< "${header}"; then
    echo "ERROR: expected a PE x86-64 DLL." >&2
    FAIL=1
  fi

  # Here-strings rather than pipes into grep -q: with pipefail, grep exiting at the first
  # match would SIGPIPE the writer and turn a match into a failure.
  local private
  private=$("${objdump_cmd}" -p "${lib}")

  # Only KERNEL32 and the UCRT (api-ms-win-crt-*, part of Windows 10 and later) may be
  # imported: the C++ runtime (libc++, libunwind) must be linked in statically.
  echo "-- imported DLLs (${objdump_cmd} -p) --"
  local imports unexpected
  imports=$(sed -n 's/^[[:space:]]*DLL Name:[[:space:]]*//p' <<< "${private}")
  echo "${imports}"
  unexpected=$(grep -viE '^(kernel32\.dll|api-ms-win-crt-[a-z0-9-]+\.dll)$' <<< "${imports}" || true)
  if [ -n "${unexpected}" ]; then
    echo "ERROR: unexpected DLL dependencies: ${unexpected}" >&2
    FAIL=1
  fi

  echo "-- exported symbols (${objdump_cmd} -p) --"
  for sym in "${REQUIRED_SYMBOLS[@]}"; do
    if grep -qw "${sym}" <<< "${private}"; then
      echo "  OK      ${sym}"
    else
      echo "  MISSING ${sym}" >&2
      FAIL=1
    fi
  done
}

LIBNAMES=(libjvector-x86_64.so libjvector-aarch64.so jvector-windows-x86_64.dll)

for LIBNAME in "${LIBNAMES[@]}"; do
  printf '\n== %s (from %s) ==\n' "${LIBNAME}" "$(basename "${JAR}")"

  # All libraries are required; missing any one is a hard failure.
  if ! unzip -p "${JAR}" "${LIBNAME}" > "${WORKDIR}/${LIBNAME}" 2>/dev/null \
      || [ ! -s "${WORKDIR}/${LIBNAME}" ]; then
    rm -f "${WORKDIR}/${LIBNAME}"
    echo "ERROR: ${LIBNAME} not found (or empty) inside ${JAR}." >&2
    echo "       Release jars must be built with -Prelease (or -Dnative.crossarch -Dnative.crosswindows)" >&2
    echo "       on a Linux x86_64 host to bundle all three libraries." >&2
    OVERALL_FAIL=1
    continue
  fi

  LIB="${WORKDIR}/${LIBNAME}"
  FAIL=0

  echo "-- file --"
  file "${LIB}"

  if [[ "${LIBNAME}" == *.dll ]]; then
    verify_dll "${LIB}"
  else
    ARCH="${LIBNAME#libjvector-}"; ARCH="${ARCH%.so}"

    echo "-- architecture (readelf -h) --"
    if command -v readelf &>/dev/null; then
      MACHINE_LINE=$(readelf -h "${LIB}" | grep -i 'Machine:')
      echo "${MACHINE_LINE}"
      if [ "${ARCH}" = "aarch64" ]; then
        EXPECTED_MACHINE="AArch64"
      else
        EXPECTED_MACHINE="X86-64"
      fi
      if [[ "${MACHINE_LINE}" != *"${EXPECTED_MACHINE}"* ]]; then
        echo "ERROR: expected a ${EXPECTED_MACHINE} shared object, got: ${MACHINE_LINE}" >&2
        FAIL=1
      fi
    else
      echo "WARNING: readelf not available on this OS, skipping architecture check (rely on 'file' output above)." >&2
    fi

    echo "-- dynamic dependencies (ldd) --"
    if command -v ldd &>/dev/null; then
      LDD_OUT=$(ldd "${LIB}" 2>&1 || true)
      echo "${LDD_OUT}"
      if echo "${LDD_OUT}" | grep -qi "not found"; then
        echo "ERROR: unresolved shared library dependencies detected above." >&2
        FAIL=1
      fi
    else
      echo "WARNING: ldd not available on this OS (e.g. macOS); use 'otool -L ${LIBNAME}' manually if needed." >&2
    fi

    # Note that an exhaustive check of exported symbols is not strictly necessary, because the
    # Java code will load but fail at runtime if any of the expected symbols are missing. But
    # this check is a useful sanity-check to catch any accidental changes to the native code that
    # would break the Java code, and to catch any accidental changes to the build process that
    # would result in a library that doesn't export the expected symbols.
    echo "-- exported symbols (nm) --"
    if command -v nm &>/dev/null; then
      SYMBOLS=$(nm -D "${LIB}" 2>/dev/null || nm "${LIB}" 2>/dev/null || true)
      for sym in "${REQUIRED_SYMBOLS[@]}"; do
        # Mach-O (macOS) nm output underscore-prefixes C symbols; ELF (Linux) does not.
        if echo "${SYMBOLS}" | grep -qE "[[:space:]]_?${sym}\$"; then
          echo "  OK      ${sym}"
        else
          echo "  MISSING ${sym}" >&2
          FAIL=1
        fi
      done
    else
      echo "WARNING: nm not available, skipping exported-symbol check." >&2
    fi
  fi

  echo
  if [ "${FAIL}" -ne 0 ]; then
    echo "${LIBNAME} verification FAILED" >&2
    OVERALL_FAIL=1
  else
    echo "${LIBNAME} verification passed"
    VERIFIED=$((VERIFIED + 1))
  fi
done

EXPECTED=${#LIBNAMES[@]}
echo
if [ "${OVERALL_FAIL}" -ne 0 ] || [ "${VERIFIED}" -lt "${EXPECTED}" ]; then
  echo "Release verification FAILED: expected ${LIBNAMES[*]} to be present and pass all checks." >&2
  exit 1
fi

echo "All verified libraries passed"
