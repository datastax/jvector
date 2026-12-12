<!--
Copyright DataStax, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# JVector Native SIMD Library

This directory contains the C++ source for the native SIMD backends that
accelerate vector operations in JVector via the Java Foreign Function &
Memory (FFM) API, one library per platform:

| Platform | ISA tiers | Bundled as | Toolchain |
|----------|-----------|------------|-----------|
| Linux x86-64 | SSE4.2, AVX2, AVX-512 | `libjvector-x86_64.so` | GCC 12+ or clang |
| Linux AArch64 | NEON, SVE, SVE2 | `libjvector-aarch64.so` | GCC 11+ or clang |
| Windows x86-64 | SSE4.2, AVX2, AVX-512 | `jvector-windows-x86_64.dll` | On Windows: clang (MSVC ABI) + Visual Studio build tools. Release jars: cross-compiled on Linux x86-64 with llvm-mingw |

> Other platforms (e.g. macOS, Windows on ARM) are not supported yet; there
> jvector uses the Java Vector API provider.

At runtime `LibraryLoader` picks the resource from `os.name` and `os.arch`
(or uses a `libjvector` found on `java.library.path`).

---

## Directory layout

```
jvector_simd.h                - Public C ABI (symbols exported to Java via FFM)
jvector_simd.cpp              - Runtime ISA dispatcher; thin wrappers over the vtable
jvector_simd_kernels.h        - Internal C++ declarations for all ISA namespaces (auto-generated from kernel list)
jvector_simd_kernels.cpp      - Actual SIMD kernels (compiled three times, see below)
jvector_simd_kernel_list.h    - X-Macro table: single source of truth for all kernel signatures
jvector_cpu_features.h        - CPUID/XGETBV-based CPU feature detection
assert_hwy_targets.h          - Compile-time assertions that the expected HWY target is active
meson.build                   - Build description
aarch64-cross.ini             - Meson cross-compile file: build aarch64 from an x86_64 host
x86_64-cross.ini              - Meson cross-compile file: build x86_64 from an aarch64 host
x86_64-windows-cross.ini      - Meson cross-compile file: build the Windows x86_64 DLL from a Linux x86_64 host
jextract_generate_bindings.sh - Generate Java bindings from native headers using jextract
build_native_lib.sh           - Build the native library (native arch + optional cross-compile)
install_llvm_mingw.sh         - Install the pinned llvm-mingw toolchain for the Windows cross-compile
subprojects/highway.wrap      - Google Highway revision, fetched by Meson and used header-only
```

The optional oneDNN add-on (`libjvector_ash_fp16`) is a separate Meson project in
[`../onednn`](../onednn), with its own `meson.build` and `subprojects/onednn.wrap`.
libjvector never depends on it.

---

## How to build

### Prerequisites

| Tool | Minimum version | Notes |
|------|----------------|-------|
| g++ (x86-64) | GCC 12+ | Needed for the AVX3_SPR tier; `build_native_lib.sh` checks it |
| g++ (AArch64) | GCC 11+ | All three tiers (NEON, SVE, SVE2) built |
| clang++ (x86-64) | Clang any recent | Must support `-march=skylake-avx512` (Clang 7+) |
| clang++ (AArch64) | Clang any recent | NEON tier always built; SVE/SVE2 require **Clang ≥ 22** — older Clang produces a NEON-only build with a warning |
| [Meson](https://mesonbuild.com/) | 0.55 | `pip install meson` |
| [Ninja](https://ninja-build.org/) | any | `sudo apt install ninja-build` |
| CMake (oneDNN add-on only) | 3.13+ | `sudo apt install cmake`; needed in addition to Meson and Ninja |
| JDK (native ASH) | 22+ | Final FFM API; build and run the native provider with supported native-access settings |

Meson fetches Google Highway at the revision pinned in `subprojects/highway.wrap`
on the first `meson setup`; no Git submodule is needed. Offline builds can
populate `subprojects/highway` with that revision beforehand.

**Windows (x86-64):** install LLVM/clang 22 or newer (`choco install llvm`; the Visual Studio 2026
C++ library rejects older clang), Visual Studio
Build Tools (for the CRT/SDK and linker), Git for Windows (the build runs
`build_native_lib.sh` with its bash), and `pip install meson ninja`. Run Maven
from an **x64 Native Tools Command Prompt** (or after `vcvars64.bat`) so clang can
find the MSVC libraries; the script warns if `LIB` is unset. clang is used rather than
`cl.exe` because the ISA variants rely on GCC-style `-march` flags and Highway's AVX-512
targets. The C runtime is linked statically, so the DLL has no redistributable dependency.
The C++ tests need gtest; to build it from source, run `meson wrap install gtest` in this directory
and add `--force-fallback-for=gtest_main -Ddefault_library=static` to `meson setup`.
The oneDNN add-on is Linux-only: on Windows `-Dnative.onednn=true` is ignored with a warning.

The Maven build runs automatically on all of these platforms (profiles
`unix-amd64-profile` for Linux and `windows-x86_64-profile`);
pass `-Dnative.skip=true` to build the jar without a bundled library.

**Using it on Windows:** `mvn package` builds `jvector-0.dll`, bundles it into that
machine's `jvector-native` jar as `jvector-windows-x86_64.dll`, and `LibraryLoader` extracts and
loads it at runtime. With JDK 22+ and `jvector-native` on the classpath it is selected automatically
(run with `--enable-native-access=ALL-UNNAMED`); look for `Using NativeVectorizationProvider` in the
log, or pass `-Djvector.vectorization_provider=native` to make a load failure an error instead of a
silent fallback to the Java Vector API. Use `JVECTOR_MAX_ISA=avx2` (or `sse42`, `avx3`, ...) to cap the
instruction set.

> **AArch64 compiler note:** On Clang < 22, the SVE and SVE2 tiers are
> automatically skipped at configure time (`meson setup` prints a warning).
> The resulting library contains only the NEON tier and falls back to it at
> runtime even on SVE2-capable hardware (e.g. Graviton 4).  Upgrade to
> Clang ≥ 22 or use GCC to get full SVE/SVE2 acceleration.

For ASH, the oneDNN add-on is the preferred projection implementation for FP32
encoding batches and FP16/INT8 queries where supported. It is built from the pinned
source and bundled; users do not need a separately installed `libdnnl`. Building
oneDNN takes a few minutes, so it is off by default and enabled with
`-Dnative.onednn=true` (Maven) or `true` as the script's third argument; CI and
the release profile enable it. A first online build needs access to the source URL
in `../onednn/subprojects/onednn.wrap`; offline builds can populate that exact
revision beforehand. On Ubuntu, install the native build prerequisites with:

```bash
sudo apt-get install g++ meson ninja-build cmake
```

### Build steps

Run the build script from this directory:

```bash
bash src/build_native_lib.sh [buildtype] [crossarch] [onednn] [windows]
```

Parameters (all optional):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `buildtype` | `release` | `release`, `debug`, or `debugoptimized` |
| `crossarch` | `false` | Set to `true` to also cross-compile for the other arch |
| `onednn` | `false` | Set to `true` to also build and bundle the oneDNN add-on (FP32 batch, FP16 query projection, and INT8 on CPUs without AVX-512 VNNI) |
| `windows` | `false` | Set to `true` to also cross-compile `jvector-windows-x86_64.dll` (Linux x86_64 hosts; see [Cross-compilation](#build-the-windows-dll-from-a-linux-x86_64-host)) |

To include oneDNN:

```bash
bash src/build_native_lib.sh release false true
```

The script:
1. Detects the host OS (`uname -s`: Linux, or Windows under Git Bash/MSYS) and
   arch (`uname -m`: x86_64 or aarch64).
2. Verifies prerequisites (a C++ compiler, meson, ninja; cmake when oneDNN is on).
3. Always builds the **native arch** library into `target/meson-build-<arch>/`.
4. If `crossarch=true`, also cross-compiles the **other arch** library into
   `target/meson-build-<other-arch>/` using the bundled cross-compile file.
5. Copies each built library (`.so` or `.dll`) to
   `jvector-native/target/meson-build/` under its bundled name from the table above
   (relative to the repository root), which Maven includes as a resource.
6. If `onednn=true`, builds the separate `../onednn` project into
   `target/meson-build-onednn-<arch>/` and copies `libjvector_ash_fp16-<arch>.so` beside it.
7. If `windows=true`, cross-compiles the Windows DLL into `target/meson-build-windows-x86_64/`
   and copies it beside the others as `jvector-windows-x86_64.dll`.
   The script does not strip or split debug symbols.

To install all required dependencies automatically and then build, pass `--auto-install-deps` as the first argument:

```bash
bash src/build_native_lib.sh --auto-install-deps
```

This is the easiest way to get started on a fresh Ubuntu machine. For other
distributions the script will print an error indicating which install commands
need to be added.

The build is quiet by default. A first build prints one line when each library starts and one
when it finishes; a later build prints a finish line only for a library it actually rebuilt.
Meson and Ninja output goes to `target/meson-build-<arch>.setup.log` and `.compile.log` and is
printed only if a step fails. Set `JVECTOR_NATIVE_BUILD_VERBOSE=1` to print everything,
including each command the script runs.

### Cross-compilation

Both `.so` files can be produced on a single machine without access to the
target hardware.

#### Build aarch64 from an x86_64 host

Install the cross-toolchain:

```bash
sudo apt-get install -y g++-aarch64-linux-gnu
```

Build both libraries:

```bash
bash src/build_native_lib.sh release true
# produces (relative to the repository root):
# jvector-native/target/meson-build/libjvector-x86_64.so
# jvector-native/target/meson-build/libjvector-aarch64.so
```

#### Build x86_64 from an aarch64 host

Install the cross-toolchain:

```bash
sudo apt-get install -y g++-x86-64-linux-gnu
```

Build both libraries:

```bash
bash src/build_native_lib.sh release true
# produces (relative to the repository root):
# jvector-native/target/meson-build/libjvector-aarch64.so
# jvector-native/target/meson-build/libjvector-x86_64.so
```

#### Build the Windows DLL from a Linux x86_64 host

Release jars carry the Windows library too, cross-compiled on Linux with
[llvm-mingw](https://github.com/mstorsjo/llvm-mingw) (clang targeting the MinGW ABI with the
UCRT). Install the pinned toolchain once; it goes to `~/.cache/jvector`, where the build
script finds it (or pass `--auto-install-deps` to have the script download it):

```bash
bash src/install_llvm_mingw.sh
```

Build the Linux library and the Windows DLL:

```bash
bash src/build_native_lib.sh release false false true
# produces (relative to the repository root):
# jvector-native/target/meson-build/libjvector-x86_64.so
# jvector-native/target/meson-build/jvector-windows-x86_64.dll
```

The DLL links libc++ and libunwind statically, so it imports only `KERNEL32.dll` and the
UCRT (`api-ms-win-crt-*.dll`, part of Windows 10 and later); CI checks this. MinGW-w64 GCC
is not used because it cannot realign the stack past 16 bytes on Windows (GCC bug 54412),
so spilled AVX2/AVX-512 registers could fault. CI tests the cross-built DLL on Windows
(`unit-tests-native-desktop.yaml`). To move to a newer llvm-mingw, update the version and
sha256 in `install_llvm_mingw.sh` together.

The cross-compile file used for each direction lives in this directory:

| File | Direction |
|------|-----------|
| [`aarch64-cross.ini`](aarch64-cross.ini) | x86_64 host → aarch64 target |
| [`x86_64-cross.ini`](x86_64-cross.ini) | aarch64 host → x86_64 target |
| [`x86_64-windows-cross.ini`](x86_64-windows-cross.ini) | Linux x86_64 host → Windows x86_64 target (llvm-mingw) |

Meson reads the cross file (via `--cross-file`) and sets
`host_machine.cpu_family` to the target arch, which causes `meson.build` to
select the correct ISA variant list (x86 tiers vs AArch64 tiers) automatically.

### Building with Maven

From the project root, the recommended ASH build includes oneDNN:

```bash
mvn -pl jvector-native -am package -Dnative.onednn=true
```

It requires the CMake prerequisite above. The commands below build only the
Highway library; append `-Dnative.onednn=true` to include oneDNN. The `release`
profile turns it on.

**Native arch only — release (default):**
```bash
mvn clean install
```

**Native arch only — debug:**
```bash
mvn clean install -Dnative.debug
```

**Native arch only — debug-optimized:**
```bash
mvn clean install -Dnative.debugoptimized
```

**Both architectures (native + cross-compiled):**
```bash
mvn clean install -Dnative.crossarch
```

**Both architectures, debug build:**
```bash
mvn clean install -Dnative.crossarch -Dnative.debug
```

**Host library plus the Windows DLL (Linux x86_64):**
```bash
mvn clean install -Dnative.crosswindows
```

The `-Dnative.crossarch` flag activates the `native.crossarch` Maven profile,
which passes `crossarch=true` as the second argument to `build_native_lib.sh`;
`-Dnative.crosswindows` likewise passes `windows=true` as the fourth.
Without them, only the library for the host platform is built.
Cross-compilation is Linux-only.

The `release` profile turns on `crossarch`, `onednn` and `crosswindows`, so a release
built on Linux x86_64 bundles `libjvector-x86_64.so`, `libjvector-aarch64.so` and
`jvector-windows-x86_64.dll`, and `LibraryLoader` picks the one for the running platform.
It needs the aarch64 GNU cross toolchain, CMake and llvm-mingw installed as described above.

### Manual meson build

**Native build:**
```bash
cd jvector-native/src/main/native
meson setup ../../../target/meson-build-x86_64 . --wipe --buildtype=release
meson compile -C ../../../target/meson-build-x86_64
```

**Cross-compile aarch64 from x86_64:**
```bash
cd jvector-native/src/main/native
meson setup ../../../target/meson-build-aarch64 . --wipe \
    --cross-file aarch64-cross.ini --buildtype=release
meson compile -C ../../../target/meson-build-aarch64
```

The versioned output (e.g. `libjvector.so.0.1.0`) is the real file; copy and
rename it to `jvector-native/target/meson-build/libjvector-<arch>.so` (relative
to the repository root) before Maven processes resources to make it available to
`LibraryLoader`. On Windows the output is `jvector-0.dll`; copy it as
`jvector-native/target/meson-build/jvector-windows-x86_64.dll`.

A hand build also builds the gtest program and benchmarks when their libraries are
found; pass `-Dtests=false -Dbenchmarks=false` to build only the library, as
`build_native_lib.sh` does (options in [`meson_options.txt`](meson_options.txt)).

### Generating Java bindings for native code

Jextract is used for generating Java bindings, which are checked in to git.
These need to be regenerated if the public header file changes. This is done by
running the jextract script:

```bash
bash src/jextract_generate_bindings.sh  # uses jextract from the PATH
```

After regeneration the script automatically patches the generated file to add
`Linker.Option.critical(true)` to every downcall, which avoids heap allocation
on each call.

The script also generates `NativeAshOneDnn` (with `jvector_ash_fp16_result`) from
the oneDNN add-on header, `src/main/onednn/src/jvector_ash_fp16.h`, which declares
the FP16, INT8 and FP32-batch ASH projection entry points. Those calls run
long oneDNN work, so they are not patched to critical downcalls. The add-on is
optional and older builds may lack newer entry points, so callers check
`NativeASHAddOn.unavailable(...)` before their first call.

You can streamline your combined Java + C++ workflow while building by asking
maven to call the script for you. You still need to manually update the
consumers of those bindings if the signatures change.

```bash
mvn compile -Dnative.jextract.skip=false
```

As of writing, this module supports Java 22. Newer jextract versions may
use output bindings using newer language features which break the build, so you
should ensure that you're using jextract 22. If you have multiple versions of
jextract on the system, or if it's not on the PATH, you can specify the location
via environment variable:

```bash
JEXTRACT_BIN="/opt/jextract-22/bin/jextract" bash src/jextract_generate_bindings.sh
```

The same environment variable can be used when invoking the script through
maven.

---

## How to run tests

> **Standalone development tool.** The test suite is a native C++ executable
> that links directly against `libjvector.so` (`jvector-0.dll` on Windows). It exists solely to help develop
> and debug the native module — it is **not** part of the JVector Java build and
> is never invoked by Maven or the Java test harness.

The test suite uses [Google Test](https://github.com/google/googletest) and is
built automatically when `gtest_main` is available via pkg-config.
`build_native_lib.sh` (and so Maven and release builds) passes `-Dtests=false -Dbenchmarks=false`,
since it only needs the library; a hand `meson setup` builds them by default.

### Install Google Test

**Ubuntu / Debian:**
```bash
sudo apt install libgtest-dev cmake
cd /usr/src/gtest && sudo cmake . && sudo make && sudo cp lib/*.a /usr/local/lib
```

Or via vcpkg / Conan if you prefer a package manager.

### Build and run

```bash
# 1. Configure (from the native source directory)
cd jvector-native/src/main/native
meson setup ../../../target/meson-build --wipe --buildtype=debugoptimized

# 2. Compile (the test binary is only emitted when gtest is found)
meson compile -C ../../../target/meson-build

# 3. Run via meson's test runner (pretty output, parallel execution)
meson test -C ../../../target/meson-build --suite simd_kernels -v

# — or run the binary directly —
../../../target/meson-build/test_simd_kernels
```

#### What the tests cover

| Source file | What it tests |
|---|---|
| `tests/test_similarity.cpp` | `cosine_f32`, `dot_product_f32`, `euclidean_f32` across all ISA tiers |
| `tests/test_similarity_i8.cpp` | `cosine_i8`, `dot_product_i8`, `euclidean_i8` (signed int8) across all ISA tiers, including the AVX3_DL VNNI kernels |
| `tests/test_elementwise.cpp` | Element-wise vector operations |
| `tests/test_cpu_features.cpp` | CPUID feature detection |
| `tests/test_helpers.cpp` | Shared test utilities (not a test suite on its own) |

#### Forcing a specific ISA in tests

Set `JVECTOR_MAX_ISA` to cap dispatch before running:

```bash
JVECTOR_MAX_ISA=avx2 ../../../target/meson-build/test_simd_kernels
JVECTOR_MAX_ISA=sse42 ../../../target/meson-build/test_simd_kernels
```

---

## How to run benchmarks

> **Standalone development tool.** The benchmark binary links directly against
> `libjvector.so` (`jvector-0.dll` on Windows) and is intended for native-layer micro-benchmarking during
> development. It is **not** wired into the JVector Java build or any Maven
> profile.

The benchmark suite uses [Google Benchmark](https://github.com/google/benchmark)
and is built automatically when the `benchmark` pkg-config package is found.

### Install Google Benchmark

**Ubuntu / Debian:**
```bash
sudo apt install libbenchmark-dev
```

### Build and run

```bash
# 1. Configure (benchmarks are built at -O3 regardless of buildtype)
cd jvector-native/src/main/native
meson setup ../../../target/meson-build --wipe --buildtype=release

# 2. Compile
meson compile -C ../../../target/meson-build

# 3. Run all benchmarks
../../../target/meson-build/bench_simd_kernels

# Run a specific kernel
../../../target/meson-build/bench_simd_kernels --benchmark_filter=cosine_f32

# Human-readable output with extra statistics
../../../target/meson-build/bench_simd_kernels --benchmark_format=console --benchmark_repetitions=3
```

#### What the benchmarks cover

| Source file | Kernels benchmarked | Dimensions |
|---|---|---|
| `benchmarks/bench_similarity_f32.cpp` | `cosine_f32`, `dot_product_f32`, `euclidean_f32` | 128, 256, 512, 1024, 1536, 3072 |
| `benchmarks/bench_similarity_i8.cpp` | `cosine_i8`, `dot_product_i8`, `euclidean_i8` | 128, 256, 512, 1024, 1536, 3072 |

The binary dispatches to the **best ISA available on the host** at startup. Use
`JVECTOR_MAX_ISA` to benchmark a specific tier:

```bash
JVECTOR_MAX_ISA=avx2  ../../../target/meson-build/bench_simd_kernels
JVECTOR_MAX_ISA=sse42 ../../../target/meson-build/bench_simd_kernels
```

---

## How it is integrated into JVector

**x86-64 (Linux and Windows):**
```
Java caller
  └─ NativeVectorUtilSupport   (jvector-native/.../vector/)
       └─ NativeSimdOps        (jvector-native/.../vector/cnative/ — FFM glue, generated by jextract)
            └─ libjvector.so / jvector.dll   (this library, loaded at runtime by LibraryLoader)
                 └─ jvector_simd.cpp — dispatches to the best ISA vtable
                      ├─ AVX3_SPR::* (compiled with -march=sapphirerapids)
                      ├─ AVX3_DL::*  (compiled with -march=icelake-server)
                      ├─ AVX3::*     (compiled with -march=skylake-avx512)
                      ├─ AVX2::*     (compiled with -march=haswell)
                      └─ SSE42::*    (compiled with -msse4.2, scalar fallback)
```

**oneDNN ASH add-on (optional, Linux only, built with `-Dnative.onednn=true`):**
```
Java caller
  └─ NativeASHFP16Projection / NativeASHInt8Projection / NativeASHFP32BatchProjection
       └─ NativeAshOneDnn      (jvector-native/.../vector/cnative/ — FFM glue, generated by jextract)
            └─ libjvector_ash_fp16.so   (loaded at runtime by LibraryLoader)
```

**AArch64:**
```
Java caller
  └─ NativeVectorUtilSupport   (jvector-native/.../vector/)
       └─ NativeSimdOps        (jvector-native/.../vector/cnative/ — FFM glue, generated by jextract)
            └─ libjvector.so   (this library, loaded at runtime by LibraryLoader)
                 └─ jvector_simd.cpp — dispatches to the best ISA vtable
                      ├─ SVE2::*  (compiled with -march=armv9-a+sve2,   scalable VL)
                      ├─ SVE::*   (compiled with -march=armv8.4-a+sve,  scalable VL)
                      └─ NEON::*  (compiled with -march=armv8-a+crypto, baseline)
```

### Load sequence

1. `NativeVectorizationProvider` calls `LibraryLoader.loadJvector()` at startup.
2. `LibraryLoader` first tries `System.loadLibrary("jvector")` (picks up a
   `libjvector.so` or `jvector.dll` on `java.library.path`), then falls back to
   reading `os.name` and `os.arch` to select the bundled resource
   (`libjvector-x86_64.so` or `libjvector-aarch64.so` on Linux,
   `jvector-windows-x86_64.dll` on Windows), extracting it from the JAR, and
   loading it from a temp file. Other platforms have no bundled library.
3. The provider checks that `jvector_supports_abi` exists and returns 1 for the
   ABI required by the Java bindings. See [Native ABI compatibility](#native-abi-compatibility).
4. The provider checks that all bound symbols exist and calls the ISA accessor
   before making the provider available. FFM bindings resolve their function
   addresses lazily; no kernel is called before the ABI check succeeds.

### ISA dispatch

Dispatch happens **once** at C++ static-init time (before `main()`):

1. `populate_cpu_features()` issues CPUID / XGETBV (x86) or `getauxval` (AArch64) and fills a feature array.
2. `dispatch_kernels()` checks the feature array in descending capability order and returns a copy of the matching `KernelVTable`:
   - x86-64: `AVX3_SPR` ⊃ `AVX3_DL` ⊃ `AVX3` ⊃ `AVX2` ⊃ `SSE42`
   - AArch64: `SVE2` ⊃ `SVE` ⊃ `NEON`
3. All public API functions are one-liner wrappers that call through
   `kernels.<fn>`.

### ISA cap (runtime override)

Set the `JVECTOR_MAX_ISA` environment variable before starting the JVM to cap
the selected ISA without recompiling:

**x86-64:**
```bash
JVECTOR_MAX_ISA=avx3_spr  java ...  # use Sapphire-Rapids FP16 tier
JVECTOR_MAX_ISA=avx3_dl   java ...  # use Ice Lake tier
JVECTOR_MAX_ISA=avx3_vnni java ...  # use AVX-512 + VNNI tier (Cascade Lake, Cooper Lake)
JVECTOR_MAX_ISA=avx3      java ...  # use AVX-512 without VNNI even if a higher tier is available
JVECTOR_MAX_ISA=avx2      java ...  # use AVX2 even on an AVX-512 machine
JVECTOR_MAX_ISA=sse42     java ...  # force scalar/SSE4.2 fallback
```

**AArch64:**
```bash
JVECTOR_MAX_ISA=sve2  java ...   # use SVE2 tier (Graviton 4 / Neoverse V2/N2)
JVECTOR_MAX_ISA=sve   java ...   # use SVE tier  (Graviton 3 / Neoverse V1)
JVECTOR_MAX_ISA=neon  java ...   # force NEON baseline
```

Accepted values (case-sensitive): `avx3_spr`, `avx3_dl`, `avx3_vnni`, `avx3`, `avx2`, `sse42` (x86-64); `sve2`, `sve`, `neon` (AArch64).
An unrecognised value is silently ignored and full CPU detection is used.

---

## Adding a new SIMD kernel

The kernel registry is driven by the X-macro file
[`jvector_simd_kernel_list.h`](src/jvector_simd_kernel_list.h). A single entry
there auto-generates:

- the public C declaration in `jvector_simd.h` (exported to Java via FFM)
- the per-ISA `namespace` declarations in `jvector_simd_kernels.h`
- the `KernelVTable` struct member in `jvector_simd.cpp`
- the per-ISA vtable initialisers (`AVX3_SPR_vtable`, `AVX3_DL_vtable`, `AVX3_vtable`, `AVX2_vtable`, `SSE42_vtable`)
- the public C wrapper function that dispatches through `kernels`

This means adding a new kernel, e.g. `my_new_op_f32`, only requires **two
steps** plus a Java call site.

### 1. Register the kernel in `jvector_simd_kernel_list.h`

Add one `KERNEL_ENTRY` line inside `JVECTOR_SIMD_KERNEL_LIST`:

```cpp
// KERNEL_ENTRY(return_type, function_name, (param_declarations), (param_names))
KERNEL_ENTRY(float, my_new_op_f32, (const float *a, size_t length), (a, length)) \
```

- **`param_declarations`** — full parameter list including types and names
  (used in declarations and the public wrapper signature).
- **`param_names`** — parameter names only, used to forward the call from the
  public wrapper into `kernels.my_new_op_f32(...)`.

That single line is sufficient for the public C ABI (`jvector_simd.h`), the
vtable struct, all five vtable initialisers, and the dispatch wrapper. No other
boilerplate files need to be edited.

### 2. Implement the kernel in `jvector_simd_kernels.cpp`

The file is compiled three times (once per base ISA — `AVX3`, `AVX2`, `SSE42`
— via different `-DJV_ISA=<NS>` / `-march=` flags), so a single implementation
body covers those tiers. Use Highway intrinsics so the compiler emits the right
instructions for each target:

```cpp
namespace JV_ISA {   // expands to AVX3 / AVX2 / SSE42 at compile time

HWY_FLATTEN float my_new_op_f32(const float* HWY_RESTRICT a, size_t length)
{
    const ScalableTag<float> d;
    auto sum = Zero(d);
    size_t i = 0;
    for (; i + Lanes(d) <= length; i += Lanes(d))
        sum = Add(sum, LoadU(d, a + i));
    // scalar tail
    for (; i < length; ++i) sum = Add(sum, Set(d, a[i]));
    return ReduceSum(d, sum);
}

} // namespace JV_ISA
```

`HWY_FLATTEN` ensures the compiler inlines all Highway helpers into one body,
preventing cross-ISA call overhead.

#### AVX3_DL / AVX3_SPR overrides

`AVX3_DL` and `AVX3_SPR` each have their own dedicated source file
(`jvector_avx3_dl_kernels.cpp` and `jvector_avx3_spr_kernels.cpp`) and inherit
all vtable slots from the tier below via the vtable chain
`AVX3 → AVX3_DL → AVX3_SPR`.

**Key invariant — avoid code bloat:** only put a kernel in a tier-specific file
if it genuinely requires an instruction unavailable in the tier below (e.g.
`avx512fp16` for SPR, or VNNI/VBMI for DL). A kernel that Highway compiles
identically under both `-march=skylake-avx512` and `-march=icelake-server`
belongs in `jvector_simd_kernels.cpp`, not in the tier file. The vtable
inheritance means the AVX3 function pointer is reused by DL and SPR at zero
additional `.text` cost — the kernel's machine code exists exactly once.

To give `AVX3_DL` or `AVX3_SPR` a specialised implementation of `my_new_op_f32`:

1. Add the function body to the appropriate tier file inside its namespace.
2. Override the vtable slot in `jvector_simd.cpp` using the lambda pattern:

```cpp
static const KernelVTable AVX3_DL_vtable = []() {
    KernelVTable t = AVX3_vtable;
    t.my_new_op_f32 = AVX3_DL::my_new_op_f32;
    return t;
}();
```

#### Platform-specific override in `jvector_simd_kernels.cpp` (when Highway's auto-vectorisation is suboptimal)

In rare cases where Highway generates sub-optimal code for a particular base ISA,
write a hand-tuned path for that tier and keep the generic path for the rest.
Use `HWY_STATIC_TARGET` (the compile-time target for this translation unit) to
gate the specialisation:

```cpp
namespace JV_ISA {

HWY_FLATTEN float my_new_op_f32(const float* HWY_RESTRICT a, size_t length)
{
#if HWY_STATIC_TARGET == HWY_AVX3
    // Hand-tuned AVX-512 path
    __m512 acc = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= length; i += 16)
        acc = _mm512_add_ps(acc, _mm512_loadu_ps(a + i));
    float result = _mm512_reduce_add_ps(acc);
    for (; i < length; ++i) result += a[i];
    return result;
#else
    // Generic Highway path — works for SSE42, AVX2, and any future target
    const ScalableTag<float> d;
    auto sum = Zero(d);
    size_t i = 0;
    for (; i + Lanes(d) <= length; i += Lanes(d))
        sum = Add(sum, LoadU(d, a + i));
    for (; i < length; ++i) sum = Add(sum, Set(d, a[i]));
    return ReduceSum(d, sum);
#endif
}

} // namespace JV_ISA
```

Key points:

- `HWY_STATIC_TARGET` is defined by Highway to the active compile-time target.
  Because each ISA variant is a **separate compilation unit** (see `meson.build`),
  the preprocessor condition is resolved at compile time with zero runtime overhead.
- The available macros in `jvector_simd_kernels.cpp` are `HWY_SSE4`, `HWY_AVX2`,
  and `HWY_AVX3` (AVX-512 / Skylake-AVX512 baseline). `HWY_AVX3_DL` and
  `HWY_AVX3_SPR` are only active in their respective dedicated source files.
- Only add a specialised path when benchmarks justify the extra maintenance
  cost. The generic Highway path is usually within a few percent of hand-written
  intrinsics.
- Raw intrinsics (`_mm512_*`, `_mm256_*`) require the corresponding headers
  (`<immintrin.h>`). Highway already includes them transitively, so no
  additional `#include` is needed.

### 3. Add the Java call site

In `NativeVectorUtilSupport.java` (or wherever appropriate), call through
`NativeSimdOps`:

```java
public float myNewOp(VectorFloat<?> a) {
    return NativeSimdOps.my_new_op_f32(
        ((MemorySegmentVectorFloat) a).get(), a.length());
}
```

Override the corresponding method in the `VectorUtilSupport` interface if one
exists, or add a new interface method and update `PanamaVectorUtilSupport` with
a pure-Java fallback first.

---

## Adding a new Highway ISA tier

Use this process when you need an entirely new ISA tier — a distinct
`-march=` compilation unit with its own vtable slot — rather than a new kernel
within an existing tier. A tier is appropriate when a new ISA extension (e.g.
native FP16, BF16, or AMX arithmetic) requires a different compiler target than
any existing tier, so the kernels cannot share a compilation unit with
`jvector_simd_kernels.cpp`.

The pattern is deliberately **minimal**: the new tier inherits every slot from
the nearest lower tier and overrides only the kernels that actually benefit.
This keeps the per-tier source file small and avoids maintaining a full
duplicate of `jvector_simd_kernels.cpp`.

### Step 1 — Declare the namespace (`jvector_simd_kernel_list.h` and `jvector_simd_kernels.h`)

The kernel list drives declaration of every ISA namespace. Two changes are
needed:

**`jvector_simd_kernel_list.h`** — add any kernels that are new to this tier
(i.e. kernels whose signatures do not yet exist in any namespace). If the tier
only overrides existing kernels with a better implementation, no new
`KERNEL_ENTRY` lines are needed; the existing signatures already cover the new
namespace.

**`jvector_simd_kernels.h`** — add a `DECLARE_SIMD_KERNELS` call for the new
namespace so that `jvector_simd.cpp` can reference `MY_NEW_TIER::my_kernel`:

```cpp
DECLARE_SIMD_KERNELS(MY_NEW_TIER)
DECLARE_SIMD_KERNELS(AVX3_SPR)
DECLARE_SIMD_KERNELS(AVX3_DL)
DECLARE_SIMD_KERNELS(AVX3)
DECLARE_SIMD_KERNELS(AVX2)
DECLARE_SIMD_KERNELS(SSE42)
```

The order does not matter — these are just forward declarations.

### Step 2 — Add the `MaxIsa` enum value (`jvector_simd.cpp`)

`MaxIsa` controls the `JVECTOR_MAX_ISA` override and the dispatch ordering.
Add the new tier above `AVX3_SPR` in ascending capability order:

```cpp
// jvector_simd.cpp
enum class MaxIsa { Unset = -1, SSE42 = 0, AVX2 = 1, AVX3 = 2, AVX3_VNNI = 3, AVX3_DL = 4, AVX3_SPR = 5, MY_NEW_TIER = 6 };
```

Also update `read_max_isa()` to map the corresponding string:

```cpp
if (std::strcmp(val, "my_new_tier") == 0) return MaxIsa::MY_NEW_TIER;
```

### Step 3 — Build the vtable (`jvector_simd.cpp`)

The new tier should start from the vtable of the tier directly below it and
patch only the slots it overrides. Use a lambda to inherit all slots and then
overwrite the ones that benefit:

```cpp
static const KernelVTable MY_NEW_TIER_vtable = []() {
    KernelVTable t = AVX3_SPR_vtable;          // inherit all slots from lower tier
    t.my_kernel = MY_NEW_TIER::my_kernel;      // override only what benefits
    return t;
}();
```

Avoid copying the full `JVECTOR_SIMD_KERNEL_LIST` xmacro expansion for the new
tier unless *every* kernel needs a different implementation; the lambda
inheritance approach keeps the diff small and makes it obvious which slots
differ.

### Step 4 — Add the CPUID gate in `dispatch_kernels()` (`jvector_simd.cpp`)

Insert the new check at the **top** of the dispatch chain, before the `AVX3_SPR`
check:

```cpp
// MY_NEW_TIER requires AVX3_SPR baseline plus <your feature bits>
if (max_isa != MaxIsa::SSE42 && max_isa != MaxIsa::AVX2
    && max_isa != MaxIsa::AVX3 && max_isa != MaxIsa::AVX3_DL
    && max_isa != MaxIsa::AVX3_SPR
    && has(CpuFeature::AVX512F) /* ... your required features ... */
    && has(CpuFeature::MY_NEW_FEATURE)) {
    return MY_NEW_TIER_vtable;
}
```

If the required CPUID bits are not yet in [`jvector_cpu_features.h`](src/jvector_cpu_features.h),
add them to the `CpuFeature` enum and populate them in
`populate_cpu_features()`.

### Step 5 — Create the kernel source file

Create `jvector_<tier>_kernels.cpp` containing only the kernels that justify
the new tier:

```cpp
#include "jvector_simd.h"
#include "hwy/highway.h"
#include "assert_hwy_targets.h"

namespace hn = hwy::HWY_NAMESPACE;

namespace MY_NEW_TIER {

HWY_FLATTEN float my_kernel(const float *a, size_t length)
{
    // ... implementation using new ISA features ...
}

} // namespace MY_NEW_TIER
```

### Step 6 — Add a compile-time assertion (`assert_hwy_targets.h`)

Add a `JV_REQUIRE_HWY_*` guard so the build fails loudly if the compiler selects
the wrong Highway target for this translation unit. The existing checks for
`JV_REQUIRE_HWY_AVX3` and `JV_REQUIRE_HWY_AVX2` in [`assert_hwy_targets.h`](src/assert_hwy_targets.h)
show the pattern — add an `#elif` block for the new tier:

```cpp
// assert_hwy_targets.h
#elif defined(JV_REQUIRE_HWY_MY_NEW_TIER)
#if HWY_STATIC_TARGET != HWY_MY_NEW_TIER
#error "Highway did not select HWY_MY_NEW_TIER. Check compiler flags, compiler support, and Highway blocklists."
#endif
```

### Step 7 — Register the new compilation unit in `meson.build`

Add a `static_library()` entry for the new source file, passing the correct
`-march=` flag and the `JV_REQUIRE_HWY_*` guard defined above:

```meson
my_new_tier_lib = static_library(
  'simdKernels_my_new_tier',
  sources            : 'jvector_my_new_tier_kernels.cpp',
  include_directories: hwy_inc,
  cpp_args           : ['-march=<target-arch>',
                        '-DHWY_COMPILE_ONLY_STATIC',
                        '-DJV_REQUIRE_HWY_MY_NEW_TIER',
                        '-DJV_ISA=MY_NEW_TIER',
                        '-fvisibility=hidden'],
)
```

Then append it to `isa_libs` so it is linked into `libjvector.so`:

```meson
isa_libs += my_new_tier_lib
```

### Step 8 — Update documentation

- Update the architecture diagram in the **How it is integrated into JVector**
  section above.
- Add the new `JVECTOR_MAX_ISA` value to the **ISA cap** section.

## Native ABI compatibility

### Querying support

The Java provider requires ABI 1. Before resolving kernel bindings it calls this
export from [`src/jvector_simd.h`](src/jvector_simd.h):

```c
int32_t jvector_supports_abi(int32_t abi);
```

The native library stores an explicit set of supported ABI IDs, initially `{1}`,
in [`src/jvector_simd.cpp`](src/jvector_simd.cpp). The query returns exactly 1 for
a supported ID and 0 for any other ID, including nonpositive and unknown IDs.
C and C++ consumers can call the same query before using an ABI's entry points.
The query's name, signature, and return convention are permanent bootstrap
contracts; they must remain unchanged when new ABIs are introduced.

The Java JAR requires one ABI, rather than a particular native release number.
For example, if a future Java release requires ABI 2:

| Native supported set | Java requires ABI 1 | Java requires ABI 2 |
| --- | --- | --- |
| `{1}` | Accept | Reject |
| `{1, 2}` | Accept | Accept |
| `{2}` | Reject | Accept |
| Query missing | Reject | Reject |

Sets need not be contiguous. A library advertising `{1, 3}` must return 0 for
ABI 2. Never infer support for older IDs from the highest supported ID.

An unsupported ABI or missing query causes automatic Java provider selection to
fall back to Panama. Explicitly forcing native fails during initialization.
Native libraries from before this handshake are rejected, even if their kernels
might otherwise be compatible. Each release bundles a library supporting its
required ABI. A system library found through `java.library.path` is checked too;
if it loads but fails validation, selection falls back to Panama rather than
trying the bundled native copy.

### Evolving the native library

ABI IDs describe calling contracts, not JVector release numbers. Optimizations,
bug fixes that preserve the contract, and compatible additions retain the existing
ABI ID. Required-symbol checks still reject older libraries missing functions
that a newer Java release needs, even when the ABI ID is supported.

An incompatible change to a signature, data layout, or calling convention requires
a new ABI ID. To support both IDs, retain the old contract and expose changed
functions under distinct entry points, such as a new `_v2` name. Never reinterpret
an existing symbol's signature. Java bindings for each ABI must resolve the
corresponding entry points. Advertise an old ID only while its contract is still
implemented; removing it makes Java releases requiring that ID reject the library.

When changing the native interface:

1. Update the public declarations and native implementations. Keep the supported
   set in `jvector_simd.cpp` accurate. Incompatible changes also require updating
   `REQUIRED_ABI` in
   [`NativeVectorizationProvider.java`](../java/io/github/jbellis/jvector/vector/NativeVectorizationProvider.java)
   and adapting the Java callers to the new entry points.
2. Regenerate the checked-in `NativeSimdOps.java` bindings with jextract 22 when
   the public header changes. Follow [Generating Java bindings for native code](#generating-java-bindings-for-native-code).
3. Rebuild and package the native library along with the Java changes. A Java-only
   rebuild cannot add new exports to an existing library; build each shipped platform.
4. Run `TestVectorizationProviderSelection` against the rebuilt library. It covers
   the real supported set, noncontiguous test sets, unsupported and missing queries,
   missing kernels, automatic fallback, and forced-native startup failure. Update
   the fixtures and assertions when the required ABI or bound functions change.
5. For release packaging, run `jvector-native/verify_native_lib.sh` from the
   repository root against the release JAR. It requires all three shipped
   libraries (Linux x86-64 and AArch64, Windows x86-64) and checks their
   architecture, dependencies, and required exports, including
   `jvector_supports_abi`, where the inspection tools are available.
   Export inspection complements the runtime tests; it does not establish ABI
   support by itself.


<a id="ash-fp16-query-projection"></a>
## ASH query projection

ASH base-vector encoding retains FP32: batch projection prefers oneDNN and
single-vector projection uses Highway. Training uses the BLAS/LAPACK provider.
Query scoring can prepare a separate immutable FP16 or explicit INT8 view of
the same trained projection matrix. Model and graph formats do not change.

Use [Choosing ASH query-projection precision](../../../../docs/ash-projection-precision.md)
for processor-family recommendations, settings and when selection takes effect.
This section describes native build, arithmetic, ownership and diagnostics.

### FP16 behavior

FP16 uses FP16 operands with strict FP32 accumulation/output. The existing
`auto` policy prefers optimized FP16 and retains its FP32 fallback. An individual
query outside the finite FP16 range uses FP32 in automatic mode. Required `fp16`
accepts only matrix values and finite query values with magnitude at most 65504;
underflow and rounding follow IEEE binary16 arithmetic. A query with a NaN or
infinite value gets NaN outputs, as in FP32, without affecting other queries in
its batch. Input shape/aliasing errors,
allocation failures and execution errors are reported rather than hidden.

### INT8 behavior

Required `int8` prepares symmetric signed weights per output row and quantizes
each query independently, as two INT8 digits with one scale (a coarse digit and its
rounding remainder). Unsigned-input/signed-weight products accumulate in signed
32 bits. Correcting the input offset and dequantizing produces FP32 output.

On CPUs with AVX-512 VNNI the native library computes the products itself, with the
Highway kernel in `ash_projection_i8-inl.h`: the Java model owns the packed INT8
rows, row scales and row sums, and the kernel holds no state. Tiles use 512-bit
registers on the AVX3_SPR tier (Sapphire Rapids and later) and 256-bit registers on
the AVX3_DL tier (Ice Lake, AMD Zen 4/5) and the AVX3_VNNI tier (Cascade Lake,
Cooper Lake). Other CPUs use the oneDNN add-on described below, which only CPUs
with AVX-VNNI but not AVX-512 need; `JVECTOR_ASH_INT8_ONEDNN` selects it everywhere.
Both compute the same integers, so their outputs are identical. Scales, quantization and rescaling use FP32 arithmetic. A nonzero operand whose
scale rounds to zero is rejected before integer conversion. A nonfinite matrix
value is rejected; a query with a NaN or infinite value gets NaN outputs, as in
FP32, without affecting other queries in its batch. Output rescaling retains
ordinary FP32 overflow behavior.

In the oneDNN add-on, only the INT8 quantization and batch-projection functions use
an AVX2 compiler target. The generic model-creation guard runs first and requires a
qualified VNNI/AMX backend, whose ISA includes AVX2. This keeps rounding in native
instructions without changing FP16/FP32 or library-wide compiler settings.

The add-on's qualified oneDNN VNNI/AMX kernels preserve full-range integer dot products. Legacy
kernels can saturate at a 16-bit intermediate; INT8 rejects them rather than
silently changing the quantization range. Both the effective oneDNN ISA and the
selected primitive are checked. CPU vendor names do not control dispatch.
The 65535-column bound prevents signed 32-bit accumulation overflow.

Explicit INT8 reports unsupported backends without substituting another
precision. The loader validates the existing add-on ABI before binding its
symbols. Invalid operands, numeric range failures, allocation failures and
unexpected execution failures retain distinct error categories across FFM.

### Recommended oneDNN build and package

Native Maven and direct-script builds include oneDNN when asked to
(`-Dnative.onednn=true`, or `true` as the script's third argument) on the supported
Linux platforms; the `release` profile and CI turn it on. Use JDK 22 or newer. It is
**automatically preferred** for FP32 encoding batches and supported FP16 queries;
INT8 is available through explicit selection. Highway stays independent and supplies
FP32 fallback when the add-on or the requested operation is unavailable:


```bash
mvn -pl jvector-native -am package -Dnative.onednn=true
```

For a direct native build:

```bash
bash src/build_native_lib.sh release false true
```

The recommended oneDNN build requires CMake 3.13+ in addition to the native prerequisites. Meson
fetches the exact oneDNN revision pinned in `../onednn/subprojects/onednn.wrap`; an offline
build can populate `../onednn/subprojects/onednn` with that revision beforehand. oneDNN is
built with the sequential CPU runtime, no GPU support, and only inference
matrix-multiplication/reorder primitives. Its dispatcher selects supported CPU
instructions at runtime; the build does not use `-march=native`.

oneDNN is statically linked into `libjvector_ash_fp16-<arch>.so`, so the jar
carries one self-contained add-on and needs no system oneDNN. Maven packages
this library and the upstream license/third-party notices beside the Highway
resource. The existing architecture-aware loader first tries the system library
path, then extracts the matching classpath resource. No external `libdnnl` or
benchmark-specific path is required. The resource keeps its existing FP16 name
for binary compatibility but supplies FP32 batch and FP16/INT8 query projection.
Without `-Dnative.onednn=true` (the default) the build leaves oneDNN projection out
of the package and removes stale add-on resources from previous builds; Highway FP32
is then used.
The optional component is Linux-only (x86-64 and AArch64), although the native module also
supports Windows x86-64;
cross-compilation still requires the corresponding target toolchain.

FP32 batch projection retains the original FP32 matrix and uses sequential
oneDNN SGEMM without converting database operands to FP16. Single-vector encoding
continues to use Highway FP32. The FP32 loader validates the same ABI as FP16;
missing/older add-ons and unsupported operations keep Highway. FP16 automatic
mode additionally falls back for operands outside FP16's finite range. Explicit
`fp16` and `int8` modes require support; invalid inputs, allocation failures and execution
errors propagate. See [implementation and measured encoding scope](../../../../docs/native-ash-preparation.md#onednn-fp32-encoding-projection).

### Ownership, parallelism and tests

Each model owns its immutable prepared low-precision weights and execution
plans. Java automatic arenas release the native context when it becomes
unreachable. Each calling thread reuses its conversion, staging and scratch
buffers; neither thread-local cache retains the model or weights. Calls use
ordinary FFM downcalls. oneDNN starts no search workers or nested thread pool.
Concurrent callers use the same immutable model with separate workspaces.

The native-module Java tests retain FP32 coverage and check FP16 against an
independent rounded-operand oracle, irregular and large dimensions, numeric
boundaries, input guards, model switching, concurrent platform/virtual threads,
query-only precision and loading without the optional library. INT8 tests additionally
cover full-range integer accumulation, FP32 scale underflow/overflow guards, batch tails,
concurrent model switching, lazy packed-weight accounting, ABI compatibility and
required-mode rejection of legacy integer kernels. On a machine
known to support FP16, require both oneDNN paths rather than capability skips with:

```bash
mvn -pl jvector-native -am test -Dnative.onednn=true -Djvector.test.requireFp16=true -Djvector.test.requireFp32OneDnn=true
```

On VNNI/AMX hardware, require INT8 execution instead of capability skips:

```bash
mvn -pl jvector-native -am test -Djvector.test.requireInt8=true
```

No INT8 diagnostics are printed unconditionally. For a separate diagnostic run,
use oneDNN's standard verbose mode to inspect the selected primitive:

```text
ONEDNN_VERBOSE=1 java ... -Djvector.ash.queryProjection=int8 ...
```

Keep verbose diagnostics out of reported timing runs.

With Google Test installed, Meson also builds `test_ash_fp16`; run it with
`meson test -C <build-directory> --suite ash_fp16 --print-errorlogs`.

For projection throughput, use the built-in `DistancesASH` comparison with
`-Djvector.bench.int8-projection=true`. The existing `jvector.bench.recall`
setting controls optional exhaustive scans; leave it false for projection-only
measurements. Graph recall and latency are measured separately with BenchYAML.

For performance validation, use the standard BenchYAML query path on identical
saved graphs for `fp32`, `auto`/`fp16` or explicit `int8`. Include normal query preparation in
its timers and compare recall@10 as well as QPS. Control CPU affinity and NUMA
memory placement consistently across runs; otherwise projection locality can
obscure the precision comparison. Do not include compilation or another active
benchmark in the query measurement interval.


### Concurrent query integration

ASH can combine independent queries when the selected projection advertises
batch support. FP16 uses true oneDNN matrix multiplication and INT8 the Highway
VNNI kernel (or oneDNN on CPUs without AVX-512 VNNI), each retaining a singleton path. Applications continue
to issue synchronous searches; no query executor or nested native thread pool
is created. Base-vector encoding and training remain FP32.

Database developers should follow [Integrating ASH queries into a database](../../../../docs/ash-query-integration.md)
for caller concurrency, bounded admission, resource ownership and latency
validation. The [maintainer design](../../../../docs/ash-query-batching-design.md)
describes coordination separately. Native batch entry points accept counts above
eight; internal micro-tiling does not restrict their API.
