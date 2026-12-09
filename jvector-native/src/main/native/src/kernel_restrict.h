/*
 * Copyright DataStax, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Include in each kernel source after "hwy/highway.h".
//
// Kernels are declared in jvector_simd_kernels.h without restrict and defined with HWY_RESTRICT
// on their pointer parameters. The Itanium C++ ABI (Linux, and MinGW on Windows) leaves restrict
// on a parameter out of the symbol name, so the two match. The MSVC ABI (clang targeting
// x86_64-pc-windows-msvc, which defines _MSC_VER) encodes __restrict in the name, so every such
// kernel would be undefined when jvector_simd.cpp links against it. Under that ABI, drop the
// qualifier from the kernel definitions. Highway's own functions are already parsed by now and
// keep it.

#ifndef JVECTOR_KERNEL_RESTRICT_H
#define JVECTOR_KERNEL_RESTRICT_H

#if defined(_MSC_VER)
#  undef HWY_RESTRICT
#  define HWY_RESTRICT
#endif

#endif // JVECTOR_KERNEL_RESTRICT_H
