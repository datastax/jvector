#!/bin/bash
#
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

# Installs the pinned llvm-mingw toolchain (clang targeting Windows, MinGW ABI, UCRT) used to
# cross-compile jvector-windows-x86_64.dll on a Linux x86_64 host. build_native_lib.sh looks for
# it in the same default location, so release machines and CI only need to run this once.
#
# Usage: install_llvm_mingw.sh [--print-bin-dir] [install-root]
#   install-root     default: ${XDG_CACHE_HOME:-~/.cache}/jvector
#   --print-bin-dir  print the toolchain's bin directory and exit without installing
#
# To move to a newer release, update the version and its sha256 (shown on the GitHub release page)
# together.

set -e

LLVM_MINGW_VERSION="20261202"
LLVM_MINGW_SHA256="a6e2251b0e80035795726afe6b8f5be7c095826ff28434188ce18c4b82f0802b"
LLVM_MINGW_NAME="llvm-mingw-${LLVM_MINGW_VERSION}-ucrt-ubuntu-22.04-x86_64"
LLVM_MINGW_URL="https://github.com/mstorsjo/llvm-mingw/releases/download/${LLVM_MINGW_VERSION}/${LLVM_MINGW_NAME}.tar.xz"

PRINT_ONLY=false
if [ "$1" == "--print-bin-dir" ]; then PRINT_ONLY=true; shift; fi
INSTALL_ROOT="${1:-${XDG_CACHE_HOME:-${HOME}/.cache}/jvector}"
TOOLCHAIN_DIR="${INSTALL_ROOT}/${LLVM_MINGW_NAME}"

if [ "${PRINT_ONLY}" == "true" ]; then
  echo "${TOOLCHAIN_DIR}/bin"
  exit 0
fi

if [ -x "${TOOLCHAIN_DIR}/bin/x86_64-w64-mingw32-clang++" ]; then
  echo "llvm-mingw ${LLVM_MINGW_VERSION} is already installed in ${TOOLCHAIN_DIR}"
  exit 0
fi

if [ "$(uname -s)-$(uname -m)" != "Linux-x86_64" ]; then
  echo "ERROR: this llvm-mingw build runs on Linux x86_64 only." >&2
  exit 1
fi

mkdir -p "${INSTALL_ROOT}"
ARCHIVE="$(mktemp "${INSTALL_ROOT}/${LLVM_MINGW_NAME}.XXXXXX.tar.xz")"
trap 'rm -f "${ARCHIVE}"' EXIT

echo "Downloading llvm-mingw ${LLVM_MINGW_VERSION} ..."
curl --fail --location --silent --show-error --output "${ARCHIVE}" "${LLVM_MINGW_URL}"
echo "${LLVM_MINGW_SHA256}  ${ARCHIVE}" | sha256sum --check --quiet

# Extract next to the final location, then rename, so an interrupted run never leaves a
# half-extracted toolchain that looks installed.
STAGING="$(mktemp -d "${INSTALL_ROOT}/.${LLVM_MINGW_NAME}.XXXXXX")"
tar -xJf "${ARCHIVE}" -C "${STAGING}"
rm -rf "${TOOLCHAIN_DIR}"
mv "${STAGING}/${LLVM_MINGW_NAME}" "${TOOLCHAIN_DIR}"
rmdir "${STAGING}"

echo "Installed llvm-mingw ${LLVM_MINGW_VERSION} in ${TOOLCHAIN_DIR}"
