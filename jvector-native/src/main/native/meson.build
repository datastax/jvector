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

project('jvector_simd_kernels', 'cpp',
  version: '0.1.0',
  meson_version: '>= 0.55.0',
  default_options: ['cpp_std=c++17']
)

# Highway is fetched at the revision pinned in subprojects/highway.wrap and used
# header-only: HWY_COMPILE_ONLY_STATIC / HWY_COMPILE_ONLY_SCALAR bypass the
# dynamic-dispatch runtime, so only headers are needed at compile time.
highway_proj = subproject('highway')
hwy_dep = highway_proj.get_variable('highway_dep')

# Each ISA variant: name, JV_ISA namespace, and extra compiler flags.
# These all compile jvector_simd_kernels.cpp (the generic kernel file).
cpu = host_machine.cpu_family()

if cpu == 'x86_64'
  isa_variants = [
    {
      'name'     : 'avx3',
      'namespace': 'AVX3',
      'args'     : ['-march=skylake-avx512',
                    '-DHWY_COMPILE_ONLY_STATIC',
                    '-DJV_REQUIRE_HWY_AVX3'],
    },
    {
      'name'     : 'avx2',
      'namespace': 'AVX2',
      'args'     : ['-march=haswell',
                    '-maes',
                    '-DHWY_COMPILE_ONLY_STATIC',
                    '-DJV_REQUIRE_HWY_AVX2'],
    },
    {
      'name'     : 'sse42',
      'namespace': 'SSE42',
      'args'     : ['-msse4.2', '-mpclmul', '-maes',
                    '-DHWY_COMPILE_ONLY_STATIC',
                    '-DJV_REQUIRE_HWY_SCALAR'],
    },
  ]
elif cpu == 'aarch64'
  # Three tiers in ascending capability order.  SVE and SVE2 use scalable
  # Highway targets (HWY_HAVE_SCALABLE=1): Lanes() is a runtime value and
  # all loop counters are vector-length agnostic.  The fixed-width fast-paths
  # in calculate_partial_sums_* are gated behind #if !HWY_HAVE_SCALABLE.
  #
  #   NEON  — baseline AArch64.  Highway target: HWY_NEON.
  #           All Graviton generations and all Apple Silicon.
  #
  #   SVE   — Graviton 3 / Neoverse V1 and later.  Highway target: HWY_SVE.
  #           No -msve-vector-bits flag; Highway queries the VL at runtime.
  #           Requires Clang >= 22 for reliable SVE codegen via Highway.
  #
  #   SVE2  — Graviton 4 / Neoverse V2/N2 and later.  Highway target: HWY_SVE2.
  #           No -msve-vector-bits flag; Highway queries the VL at runtime.
  #           Requires Clang >= 22 for reliable SVE2 codegen via Highway.
  isa_variants = [
    {
      'name'     : 'neon',
      'namespace': 'NEON',
      'args'     : ['-march=armv8-a+crypto',
                    '-DHWY_COMPILE_ONLY_STATIC',
                    '-DJV_REQUIRE_HWY_NEON'],
    },
  ]

  cpp = meson.get_compiler('cpp')
  # SVE and SVE2 require Clang >= 22 for correct Highway SVE codegen.
  # GCC does not have this restriction; only gate on Clang.
  sve_supported = cpp.get_id() != 'clang' or cpp.version().version_compare('>=22')

  if sve_supported
    isa_variants += [
      {
        'name'     : 'sve',
        'namespace': 'SVE',
        'args'     : ['-march=armv8.4-a+sve',
                      '-DHWY_COMPILE_ONLY_STATIC',
                      '-DJV_REQUIRE_HWY_SVE'],
      },
      {
        'name'     : 'sve2',
        'namespace': 'SVE2',
        'args'     : ['-march=armv9-a+sve2',
                      '-DHWY_COMPILE_ONLY_STATIC',
                      '-DJV_REQUIRE_HWY_SVE2'],
      },
    ]
  else
    warning('Clang ' + cpp.version() + ' detected — SVE and SVE2 tiers require Clang >= 22 and will not be built. Only the NEON tier will be available.')
  endif
else
  error('Unsupported CPU family: ' + cpu + '. Supported: x86_64, aarch64.')
endif

isa_libs = []
# Extra -D flags forwarded to jvector_simd.cpp to record which tiers were built.
dispatch_defines = []
foreach isa : isa_variants
  lib = static_library(
    'simdKernels_' + isa['name'],
    sources            : 'src/jvector_simd_kernels.cpp',
    dependencies       : hwy_dep,
    cpp_args           : isa['args'] + ['-DJV_ISA=' + isa['namespace'], '-fvisibility=hidden']
  )
  isa_libs += lib
  dispatch_defines += '-DJV_HAS_' + isa['namespace'].to_upper() + '=1'
endforeach

if cpu == 'x86_64'
  # AVX3_DL (Ice Lake) tier: -march=icelake-server enables the full ICX feature
  # set (AVX3 + VNNI, VBMI, VBMI2, IFMA, BITALG, VPOPCNTDQ, GFNI, VAES, VPCLMULQDQ).
  avx3_dl_lib = static_library(
    'simdKernels_avx3_dl',
    sources            : 'src/jvector_avx3_dl_kernels.cpp',
    dependencies       : hwy_dep,
    cpp_args           : [
      '-march=icelake-server',
      '-DHWY_COMPILE_ONLY_STATIC',
      '-DJV_REQUIRE_HWY_AVX3_DL',
      '-fvisibility=hidden',
    ],
  )
  isa_libs += avx3_dl_lib

  # AVX3 with AVX-512 VNNI (Cascade Lake, Cooper Lake): only INT8 query projection, which
  # needs VNNI; every other kernel comes from the AVX3 tier.
  avx3_vnni_lib = static_library(
    'simdKernels_avx3_vnni',
    sources            : 'src/jvector_avx3_vnni_kernels.cpp',
    dependencies       : hwy_dep,
    cpp_args           : [
      '-march=cascadelake',
      '-DHWY_COMPILE_ONLY_STATIC',
      '-DJV_REQUIRE_HWY_AVX3',
      '-fvisibility=hidden',
    ],
  )
  isa_libs += avx3_vnni_lib

  # AVX3_SPR (Sapphire Rapids) tier: -march=sapphirerapids adds AVX512FP16 and
  # AVX512BF16 on top of the icelake-server feature set.
  # Requires GCC >= 12 or Clang >= 14.
  avx3_spr_lib = static_library(
    'simdKernels_avx3_spr',
    sources            : 'src/jvector_avx3_spr_kernels.cpp',
    dependencies       : hwy_dep,
    cpp_args           : [
      '-march=sapphirerapids',
      '-DHWY_COMPILE_ONLY_STATIC',
      '-DJV_REQUIRE_HWY_AVX3_SPR',
      '-fvisibility=hidden',
    ],
  )
  isa_libs += avx3_spr_lib
endif

# The JNI entry points for ASH training's BLAS and LAPACK calls (src/jvector_blas_jni.cpp) need the JDK's
# headers. build_native_lib.sh (and so Maven and releases) always passes the JDK running the build as
# jdk_home, and then they are required. A bare `meson setup` looks for a JDK itself (JAVA_HOME, else javac on
# PATH) and without one builds libjvector without the entry points, which is enough for the C++ tests; Java
# then calls BLAS and LAPACK through FFM. Meson's own 'jni' dependency is not used: before Meson 1.4 it needs
# Java as a project language, so a javac at configure time.
fs = import('fs')
jdk_home = get_option('jdk_home')
jni_required = jdk_home != ''
if not jni_required
  jdk_home = run_command('sh', '-c',
    'if [ -n "$JAVA_HOME" ]; then echo "$JAVA_HOME"; ' +
    'elif j=$(command -v javac); then dirname "$(dirname "$(readlink -f "$j")")"; fi',
    check: false).stdout().strip()
endif
jni_sources = []
jni_deps = []
if jdk_home != '' and fs.exists(jdk_home / 'include' / 'jni.h')
  jni_platform = {'linux': 'linux', 'windows': 'win32', 'darwin': 'darwin'}.get(host_machine.system(), host_machine.system())
  jni_sources = ['src/jvector_blas_jni.cpp']
  jni_deps = [declare_dependency(include_directories: include_directories(jdk_home / 'include',
                                                                          jdk_home / 'include' / jni_platform))]
elif jni_required
  error('jdk_home=' + jdk_home + ' has no include/jni.h')
else
  warning('No JDK found (JAVA_HOME or javac): libjvector is built without the BLAS and LAPACK JNI entry points. ' +
          'Pass -Djdk_home=<JDK> to include them.')
endif

# vectorUtil provides a single runtime-dispatch entry point.
# link_whole pulls every ISA object into the shared library so that no
# symbols are dropped when consumers link against it.
# abort.cc defines hwy::Abort, referenced by the SSE4 scalar fallbacks in
# generic_ops-inl.h. It was extracted from targets.cc specifically for
# projects that manage their own dispatch (google/highway#1935).
vectorutil_lib = shared_library(
  'jvector',
  sources            : ['src/jvector_simd.cpp',
                        highway_proj.get_variable('highway_abort_src')] + jni_sources,
  include_directories: include_directories('src'),
  dependencies       : [hwy_dep] + jni_deps,
  cpp_args           : ['-DJVECTOR_BUILD', '-fvisibility=hidden'] + dispatch_defines,
  link_whole         : isa_libs,
  version            : meson.project_version(),
  install            : true,
)

# Dependency object for use by executables/tests in this build tree.
vectorutil_dep = declare_dependency(
  link_with          : vectorutil_lib,
  include_directories: include_directories('src'),
)

## Example driver that exercises the runtime-dispatch API.
#executable(
#  'cpp_driver',
#  sources     : 'examples/cpp_driver.cpp',
#  dependencies: vectorutil_dep,
#)

# ---- Tests -----------------------------------------------------------------
gtest_dep = dependency('gtest_main', required: false)

if gtest_dep.found()
  # Select the architecture-specific CPU features test.
  cpu_features_test_src = cpu == 'x86_64' \
    ? 'tests/test_x86_cpu_features.cpp' \
    : 'tests/test_aarch64_cpu_features.cpp'

  simd_kernels_test = executable(
    'test_simd_kernels',
    sources     : [
      'tests/test_helpers.cpp',
      'tests/test_similarity.cpp',
      'tests/test_similarity_i8.cpp',
      'tests/test_elementwise.cpp',
      cpu_features_test_src,
    ],
    dependencies: [vectorutil_dep, gtest_dep],
  )

  test('simd_kernels', simd_kernels_test, protocol: 'gtest', suite: 'simd_kernels')

else
  warning('gtest_main not found — test_simd_kernels target will not be built. ' +
          'Install libgtest-dev (apt) or googletest (brew) and re-run meson setup.')
  run_target('test_simd_kernels',
    command: ['echo',
      'ERROR: test_simd_kernels is not available because gtest_main was not found. ' +
      'Install libgtest-dev (apt) or googletest (brew) and re-run: meson setup --wipe build'])
endif

# ---- Benchmarks ------------------------------------------------------------
gbench_dep = dependency('benchmark', required: false)

if gbench_dep.found()
  executable(
    'bench_simd_kernels',
    sources     : [
      'benchmarks/bench_similarity_f32.cpp',
      'benchmarks/bench_similarity_i8.cpp',
    ],
    dependencies: [vectorutil_dep, gbench_dep],
    cpp_args    : ['-O3'],
  )
else
  warning('Google Benchmark not found — bench_simd_kernels target will not be built. ' +
          'Install libbenchmark-dev (apt) or google-benchmark (brew) and re-run meson setup.')
  run_target('bench_simd_kernels',
    command: ['echo',
      'ERROR: bench_simd_kernels is not available because the benchmark library was not found. ' +
      'Install libbenchmark-dev (apt) or google-benchmark (brew) and re-run: meson setup --wipe build'])
endif
