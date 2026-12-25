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

#include <inttypes.h>
#include <float.h>
#include <math.h>
#include <cstring>
#include <algorithm>
#include "jvector_simd.h"
#include "hwy/highway.h"
#include "assert_hwy_targets.h"

#if JV_ARCH_AARCH64 && HWY_HAVE_SCALABLE && defined(__linux__)
#include <arm_neon.h>
#include <arm_sve.h>
#include <sys/auxv.h>
#define JV_SVE_I8MM 1
#else
#define JV_SVE_I8MM 0
#endif

// =============================================================================
// Highway macro usage in this file
// =============================================================================
//
// HWY_INLINE
//   Expands to `inline __attribute__((always_inline))` on GCC/Clang.
//   Used on every helper that participates in a hot SIMD loop to prevent the
//   compiler from ever emitting a real call and to keep register pressure
//   visible across the inlined body.  Prefer this over plain `inline` for any
//   function that contains SIMD intrinsics.
//
// HWY_FLATTEN
//   Expands to `__attribute__((flatten))`, which asks the compiler to inline
//   *all* callees into the annotated function.  Used on the public entry-points
//   (assemble_and_sum_f32, pq_decoded_cosine_similarity_f32, the three
//   distance wrappers) so that the multi-target Highway dispatch stub sees a
//   single monolithic body with no residual call overhead.
//
// HWY_RESTRICT
//   Portable spelling of `__restrict__` / `restrict`.  Tells the compiler that
//   a pointer does not alias any other pointer in scope, so loads through it
//   remain valid across stores made through a different pointer.  Applied to:
//     - Load helper parameters (e.g. LoadDup256) — ensures the loaded value is
//       treated as loop-invariant even when the caller stores to an accumulator.
//     - calculate_partial_sums_f32 inputs (codebook, query) and output
//       (partialSums) — prevents the compiler from reloading read-only inputs
//       after each write to partialSums.
//   Not needed when inputs and output already have different types (e.g.
//   float* vs unsigned char*), because C++ strict-aliasing rules already
//   guarantee they cannot alias.
//
// =============================================================================
// Highway API tutorial — intrinsics used in this file
// =============================================================================
//
// --- Tags (describe vector type and width) ---
//
// ScalableTag<T>
//   Represents the full native SIMD width for type T.
//   e.g. ScalableTag<float> is 8 lanes on AVX2, 16 lanes on AVX-512.
//   Used in the main loop bodies where we want the widest available vector.
//
// CappedTag<T, N>  /  HWY_CAPPED(T, N)
//   A tag capped to at most N lanes, even on wider ISAs.
//   Used in the small-vector fast paths (e.g. size==4, size==8) so that we
//   avoid wasting the extra lanes of a wide register on tiny inputs.
//
// Half<D>
//   Produces a tag whose lane count is half that of D.
//   Used in LoadDup256 to load 8 floats into the lower half of a 512-bit
//   register before Combine duplicates them into the upper half.
//
// Rebind<NewT, Tag>  /  RebindToSigned<Tag>
//   Produce a new tag of the same width but a different element type.
//   Used in assemble_and_sum_f32 and pq_decoded_cosine_similarity to
//   reinterpret the float-width register as uint8/uint16/int32 during the
//   index promotion pipeline.
//
// Lanes(tag)   — runtime lane count for the given tag.
// MaxLanes(tag) — compile-time upper bound on lane count (used in static_assert
//                 and constexpr branches).
//
// --- Vector type ---
//
// Vec<Tag>
//   The SIMD vector type corresponding to a tag.
//   All arithmetic and load/store operations return or accept Vec<Tag>.
//
// --- Initialisation ---
//
// Zero(tag)         — vector of all zeros; used to initialise accumulators.
// Set(tag, scalar)  — broadcast a scalar to every lane.
// Iota(tag, start)  — fill lanes with start, start+1, start+2, …
//                     Used to build the running index vector for GatherIndex.
//
// --- Loads ---
//
// LoadU(tag, ptr)        — unaligned load of Lanes(tag) elements from ptr.
// LoadN(tag, ptr, n)     — load n elements; remaining lanes are zero-padded.
//                          Used for loop tails without a branch per element.
// LoadDup128(tag, ptr)   — load 128 bits and broadcast across the full vector.
//                          Used for size==2 and size==4 query vectors so the
//                          same query chunk lines up with every centroid chunk.
// MaskedLoad(mask, tag, ptr)
//                        — load only the lanes where mask is set; others zero.
//                          Used in CosineDistance tail handling.
//
// --- Store ---
//
// StoreU(vec, tag, ptr)  — unaligned store of Lanes(tag) elements to ptr.
//
// --- Arithmetic ---
//
// Add(a, b)              — lane-wise addition.
// Sub(a, b)              — lane-wise subtraction.
// Mul(a, b)              — lane-wise multiplication.
// MulAdd(a, b, c)        — fused multiply-add: (a * b) + c.
//                          Preferred over separate Mul+Add for FMA throughput.
//
// --- Type promotion ---
//
// PromoteTo(narrower_tag, vec)
//   Zero-extends each element to the wider type.
//   Used twice in the gather pipeline: u8 → u16 → i32, so that byte offsets
//   become 32-bit gather indices without sign-extension artefacts.
//
// --- Gather ---
//
// GatherIndex(tag, base_ptr, index_vec)
//   Loads one element per lane using per-lane 32-bit indices (in elements,
//   not bytes).  Used to collect PQ lookup-table entries and codebook floats
//   whose positions are determined at runtime by the encoded offsets.
//
// --- Reductions ---
//
// ReduceSum(tag, vec)    — horizontal sum of all lanes; returns a scalar.
//
// --- Horizontal-reduction shuffles (used in calculate_partial_sums_f32) ---
//
// Shuffle2301(vec)
//   Swaps adjacent 32-bit lane pairs within each 64-bit group: [0,1,2,3] → [1,0,3,2].
//   (Name "2301" encodes source indices from lane 3 down to lane 0 per _MM_SHUFFLE
//   convention: lane3←2, lane2←3, lane1←0, lane0←1.)
//   Adding a vector with its Shuffle2301 partner sums adjacent lane pairs:
//   result[0]=result[1]=(0+1) and result[2]=result[3]=(2+3).
//
// Shuffle1032(vec)
//   Swaps the two 64-bit halves within each 128-bit block: [0,1,2,3] → [2,3,0,1].
//   Used as the second reduction step: adding those pairwise sums together
//   yields the full 4-lane horizontal sum in every lane.
//
// SwapAdjacentBlocks(vec)
//   Swaps the two 128-bit halves of each 256-bit block.
//   On AVX-512 (512-bit vector = four 128-bit blocks) this is used as the
//   first step of the size==8 horizontal reduction before Shuffle1032/2301.
//
// --- Masks ---
//
// FirstN(tag, n)
//   Returns a mask with the first n lanes set and the rest clear.
//   Used with MaskedLoad to handle the tail of a vector that doesn't fill
//   a full register.
//
// --- Combine ---
//
// Combine(d, hi, lo)
//   Concatenates two half-width vectors into one full-width vector.
//   Used in LoadDup256 to duplicate 8 floats across both halves of a
//   512-bit register (lo = hi = the same 256-bit load).
//

namespace hn = hwy::HWY_NAMESPACE;

#if !HWY_HAVE_SCALABLE
// The two helpers below rely on MaxLanes being a compile-time constant and on
// fixed-stride Combine/Half arithmetic.  They are written for fixed vector
// widths (x86, NEON) and must not be instantiated on scalable targets (SVE/SVE2)
// where MaxLanes is a loose upper bound unrelated to the runtime VL.
// Their only call sites are also inside #if !HWY_HAVE_SCALABLE blocks.

// Loads 4 floats from ptr and broadcasts them to fill the full vector D.
// Uses LoadU + Combine instead of hn::LoadDup128 to avoid a GCC 14 internal
// compiler error (ICE in convert_move/expr.cc:301) triggered by hn::LoadDup128
// (which emits ld1rq) on SVE targets.
//   MaxLanes(D) == 4  → plain LoadU (ptr holds exactly one full vector)
//   MaxLanes(D) == 8  → load 4-lane half, Combine to duplicate into both halves
//   MaxLanes(D) == 16 → load 4-lane half-of-half, Combine twice (4→8→16 lanes)
// hn::Quarter<D> does not exist in this Highway version; two applications
// of hn::Half<> are used instead.
template <class D>
HWY_INLINE hn::Vec<D> BroadcastDup128(D d, const float *HWY_RESTRICT ptr)
{
    static_assert(hn::MaxLanes(d) <= 16,
                  "BroadcastDup128 is not implemented for ISAs wider than 512-bit");
    if constexpr (hn::MaxLanes(d) > 8) {
        // 16-lane (AVX-512): half-of-half = 4 lanes; combine up twice.
        const hn::Half<hn::Half<D>> dq;
        const auto quarter = hn::LoadU(dq, ptr);
        const hn::Half<D> dh;
        const auto half = hn::Combine(dh, quarter, quarter);
        return hn::Combine(d, half, half);
    } else if constexpr (hn::MaxLanes(d) > 4) {
        // MaxLanes == 8 (AVX2): load 4-lane half, combine to full.
        const hn::Half<D> dh;
        const auto half = hn::LoadU(dh, ptr);
        return hn::Combine(d, half, half);
    } else {
        // MaxLanes == 4 (SSE4, NEON): ptr holds exactly one full vector.
        return hn::LoadU(d, ptr);
    }
}

// Loads 8 floats from ptr and broadcasts them to fill the full vector D.
// On ISAs where D is exactly 8 lanes (e.g. AVX2) this is a plain LoadU.
// On wider ISAs (e.g. AVX-512, 16 lanes) the 8 floats are loaded into the
// 256-bit half-tag and then Combine'd to duplicate them into both halves.
// NOTE: not designed for ISAs wider than 512-bit (would need additional Combine levels).
// HWY_RESTRICT tells the compiler that ptr does not alias any accumulator or
// other pointer visible at the call site, allowing it to treat all loads from
// ptr as invariant across iterations and hoist them freely.
template <class D>
HWY_INLINE hn::Vec<D> LoadDup256(D d, const float *HWY_RESTRICT ptr)
{
    static_assert(hn::MaxLanes(d) <= 16,
                  "LoadDup256 is not implemented for ISAs wider than 512-bit");
    if constexpr (hn::MaxLanes(d) > 8) {
        const hn::Half<D> dh;
        const auto half = hn::LoadU(dh, ptr);
        return hn::Combine(d, half, half);
    }
    else {
        return hn::LoadU(d, ptr);
    }
}
#endif  // !HWY_HAVE_SCALABLE

// Everything from here on is compiled once per ISA tier. It must stay inside JV_ISA: an inline function or template
// whose signature names no per-tier type would otherwise get the same symbol in every tier, and the linker would
// keep one tier's copy for all of them (unoptimized builds call it instead of inlining it).
namespace JV_ISA {

// =============================================================================
// Base Fp32 kernels
// =============================================================================

// How a kernel loads the vector it compares q with. NativeOrderLoad is the plain load. SwappedOrderLoad reads floats
// stored in the other byte order: it loads bytes (so the address need not be float-aligned, and a tail reads no byte
// past the vector) and reverses each lane's bytes as part of the load, in the same loop, with no separate pass.
struct NativeOrderLoad {
    template <class D>
    static HWY_INLINE hn::Vec<D> LoadU(D d, const float *p) { return hn::LoadU(d, p); }
    template <class D>
    static HWY_INLINE hn::Vec<D> LoadN(D d, const float *p, size_t n) { return hn::LoadN(d, p, n); }
};

struct SwappedOrderLoad {
    template <class D>
    static HWY_INLINE hn::Vec<D> LoadU(D d, const float *p)
    {
        const hn::Repartition<uint8_t, D> d8;
        const hn::RebindToUnsigned<D> du;
        const auto bytes = hn::LoadU(d8, reinterpret_cast<const uint8_t *>(p));
        return hn::BitCast(d, hn::ReverseLaneBytes(hn::BitCast(du, bytes)));
    }
    template <class D>
    static HWY_INLINE hn::Vec<D> LoadN(D d, const float *p, size_t n)
    {
        const hn::Repartition<uint8_t, D> d8;
        const hn::RebindToUnsigned<D> du;
        const auto bytes = hn::LoadN(d8, reinterpret_cast<const uint8_t *>(p), n * sizeof(float));
        return hn::BitCast(d, hn::ReverseLaneBytes(hn::BitCast(du, bytes)));
    }
};

// Dot product kernel templated on the Highway tag type, shared by the
// full-width ScalableTag path and the HWY_CAPPED fast paths.
// The 4x unrolled loop hides FMA latency; for capped tags the loop body
// is never entered for small sizes and the single-vector path handles them.
template <class LoadB = NativeOrderLoad, class LoadA = NativeOrderLoad, class Tag>
HWY_INLINE float DotProductImpl(Tag tag, const float *a, const float *b, size_t size)
{
    const size_t lanes = hn::Lanes(tag);
    auto acc0 = hn::Zero(tag), acc1 = hn::Zero(tag);
    auto acc2 = hn::Zero(tag), acc3 = hn::Zero(tag);
    size_t ii = 0;
    for (; ii + 4 * lanes <= size; ii += 4 * lanes) {
        acc0 = hn::MulAdd(LoadA::LoadU(tag, a + ii + 0*lanes), LoadB::LoadU(tag, b + ii + 0*lanes), acc0);
        acc1 = hn::MulAdd(LoadA::LoadU(tag, a + ii + 1*lanes), LoadB::LoadU(tag, b + ii + 1*lanes), acc1);
        acc2 = hn::MulAdd(LoadA::LoadU(tag, a + ii + 2*lanes), LoadB::LoadU(tag, b + ii + 2*lanes), acc2);
        acc3 = hn::MulAdd(LoadA::LoadU(tag, a + ii + 3*lanes), LoadB::LoadU(tag, b + ii + 3*lanes), acc3);
    }
    auto acc = hn::Add(hn::Add(acc0, acc1), hn::Add(acc2, acc3));
    for (; ii + lanes <= size; ii += lanes) {
        acc = hn::MulAdd(LoadA::LoadU(tag, a + ii), LoadB::LoadU(tag, b + ii), acc);
    }
    if (ii < size) {
        acc = hn::MulAdd(LoadA::LoadN(tag, a + ii, size - ii),
                         LoadB::LoadN(tag, b + ii, size - ii), acc);
    }
    return hn::ReduceSum(tag, acc);
}

// L2 square distance kernel templated on the Highway tag type, shared by
// the full-width ScalableTag path and the HWY_CAPPED fast paths.
template <class LoadB = NativeOrderLoad, class LoadA = NativeOrderLoad, class Tag>
HWY_INLINE float L2SquareDistanceImpl(Tag tag, const float *a, const float *b, size_t size)
{
    const size_t lanes = hn::Lanes(tag);
    auto acc0 = hn::Zero(tag), acc1 = hn::Zero(tag);
    auto acc2 = hn::Zero(tag), acc3 = hn::Zero(tag);
    size_t ii = 0;
    for (; ii + 4 * lanes <= size; ii += 4 * lanes) {
        auto d0 = hn::Sub(LoadA::LoadU(tag, a + ii + 0*lanes), LoadB::LoadU(tag, b + ii + 0*lanes));
        auto d1 = hn::Sub(LoadA::LoadU(tag, a + ii + 1*lanes), LoadB::LoadU(tag, b + ii + 1*lanes));
        auto d2 = hn::Sub(LoadA::LoadU(tag, a + ii + 2*lanes), LoadB::LoadU(tag, b + ii + 2*lanes));
        auto d3 = hn::Sub(LoadA::LoadU(tag, a + ii + 3*lanes), LoadB::LoadU(tag, b + ii + 3*lanes));
        acc0 = hn::MulAdd(d0, d0, acc0);
        acc1 = hn::MulAdd(d1, d1, acc1);
        acc2 = hn::MulAdd(d2, d2, acc2);
        acc3 = hn::MulAdd(d3, d3, acc3);
    }
    auto acc = hn::Add(hn::Add(acc0, acc1), hn::Add(acc2, acc3));
    for (; ii + lanes <= size; ii += lanes) {
        auto d = hn::Sub(LoadA::LoadU(tag, a + ii), LoadB::LoadU(tag, b + ii));
        acc = hn::MulAdd(d, d, acc);
    }
    if (ii < size) {
        auto d = hn::Sub(LoadA::LoadN(tag, a + ii, size - ii), LoadB::LoadN(tag, b + ii, size - ii));
        acc = hn::MulAdd(d, d, acc);
    }
    return hn::ReduceSum(tag, acc);
}

// Cosine distance kernel templated on the Highway tag type, shared by
// the full-width ScalableTag path and the HWY_CAPPED fast paths.
template <class LoadB = NativeOrderLoad, class LoadA = NativeOrderLoad, class Tag>
HWY_INLINE float CosineDistanceImpl(Tag tag, const float *a, const float *b, size_t size)
{
    const size_t lanes = hn::Lanes(tag);
    auto sum_ab = hn::Zero(tag), sum_aa = hn::Zero(tag), sum_bb = hn::Zero(tag);
    size_t ii = 0;
    for (; ii + lanes <= size; ii += lanes) {
        auto va = LoadA::LoadU(tag, a + ii);
        auto vb = LoadB::LoadU(tag, b + ii);
        sum_ab = hn::MulAdd(va, vb, sum_ab);
        sum_aa = hn::MulAdd(va, va, sum_aa);
        sum_bb = hn::MulAdd(vb, vb, sum_bb);
    }
    if (ii < size) {
        auto va = LoadA::LoadN(tag, a + ii, size - ii);
        auto vb = LoadB::LoadN(tag, b + ii, size - ii);
        sum_ab = hn::MulAdd(va, vb, sum_ab);
        sum_aa = hn::MulAdd(va, va, sum_aa);
        sum_bb = hn::MulAdd(vb, vb, sum_bb);
    }
    return hn::ReduceSum(tag, sum_ab)
           / sqrtf(hn::ReduceSum(tag, sum_aa) * hn::ReduceSum(tag, sum_bb));
}

// Returns the dot product sum(a[ii] * b[ii]).
//
// Short-vector fast paths: when the register width is wider than the vector
// (e.g. a 4-element input on AVX-512), using the full register wastes lanes
// and can hurt latency.  Capped tags keep execution in narrow registers.
template <class LoadB = NativeOrderLoad, class LoadA = NativeOrderLoad>
HWY_INLINE float DotProduct(const float *a,
                            size_t aoffset,
                            const float *b,
                            size_t boffset,
                            size_t length)
{
    a += aoffset;
    b += boffset;
#if HWY_MAX_BYTES > 16
    if (length <= 4) { return DotProductImpl<LoadB, LoadA>(HWY_CAPPED(float, 4){}, a, b, length); }
#if HWY_MAX_BYTES > 32
    if (length <= 8) { return DotProductImpl<LoadB, LoadA>(HWY_CAPPED(float, 8){}, a, b, length); }
#endif
#endif
    return DotProductImpl<LoadB, LoadA>(hn::ScalableTag<float>{}, a, b, length);
}

template <class LoadB = NativeOrderLoad, class LoadA = NativeOrderLoad>
HWY_INLINE float CosineDistance(
        const float *a, size_t aoffset, const float *b, size_t boffset, size_t length)
{
    const float *ap = a + aoffset;
    const float *bp = b + boffset;
#if HWY_MAX_BYTES > 16
    if (length <= 4) { return CosineDistanceImpl<LoadB, LoadA>(HWY_CAPPED(float, 4){}, ap, bp, length); }
#if HWY_MAX_BYTES > 32
    if (length <= 8) { return CosineDistanceImpl<LoadB, LoadA>(HWY_CAPPED(float, 8){}, ap, bp, length); }
#endif
#endif
    return CosineDistanceImpl<LoadB, LoadA>(hn::ScalableTag<float>{}, ap, bp, length);
}

template <class LoadB = NativeOrderLoad, class LoadA = NativeOrderLoad>
HWY_INLINE float L2SquareDistance(const float *a,
                                  size_t aoffset,
                                  const float *b,
                                  size_t boffset,
                                  size_t length)
{
    a += aoffset;
    b += boffset;
#if HWY_MAX_BYTES > 16
    if (length <= 4) { return L2SquareDistanceImpl<LoadB, LoadA>(HWY_CAPPED(float, 4){}, a, b, length); }
#if HWY_MAX_BYTES > 32
    if (length <= 8) { return L2SquareDistanceImpl<LoadB, LoadA>(HWY_CAPPED(float, 8){}, a, b, length); }
#endif
#endif
    return L2SquareDistanceImpl<LoadB, LoadA>(hn::ScalableTag<float>{}, a, b, length);
}

#include "ash_neighborhood-inl.h"
#include "ash_projection-inl.h"
#include "ash_symmetric-inl.h"

// INT8 projection needs VNNI; the AVX3_DL and AVX3_SPR tiers override these slots.
int ash_project_i8_available() { return 0; }
int ash_project_batch_i8(const int8_t *, const float *, const int32_t *, int, int, const float *, int,
                         unsigned char *, float *) {
    return 4;
}

HWY_FLATTEN float cosine_f32(
        const float *a, size_t aoffset, const float *b, size_t boffset, size_t length)
{
    return CosineDistance(a, aoffset, b, boffset, length);
}

HWY_FLATTEN float dot_product_f32(
        const float *a, size_t aoffset, const float *b, size_t boffset, size_t length)
{
    return DotProduct(a, aoffset, b, boffset, length);
}

HWY_FLATTEN float euclidean_f32(
        const float *a, size_t aoffset, const float *b, size_t boffset, size_t length)
{
    return L2SquareDistance(a, aoffset, b, boffset, length);
}

// The three kernels above with b stored big-endian, at any address: the same templates, with each lane's bytes
// reversed in the load. Little-endian stored vectors use the kernels above directly.
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the _be kernels assume a little-endian host");

HWY_FLATTEN float cosine_f32_be(
        const float *a, size_t aoffset, const float *b, size_t boffset, size_t length)
{
    return CosineDistance<SwappedOrderLoad>(a, aoffset, b, boffset, length);
}

HWY_FLATTEN float dot_product_f32_be(
        const float *a, size_t aoffset, const float *b, size_t boffset, size_t length)
{
    return DotProduct<SwappedOrderLoad>(a, aoffset, b, boffset, length);
}

HWY_FLATTEN float euclidean_f32_be(
        const float *a, size_t aoffset, const float *b, size_t boffset, size_t length)
{
    return L2SquareDistance<SwappedOrderLoad>(a, aoffset, b, boffset, length);
}

// The same three kernels with both a and b stored big-endian: two vectors read in place from the same store.
HWY_FLATTEN float cosine_f32_be_be(
        const float *a, size_t aoffset, const float *b, size_t boffset, size_t length)
{
    return CosineDistance<SwappedOrderLoad, SwappedOrderLoad>(a, aoffset, b, boffset, length);
}

HWY_FLATTEN float dot_product_f32_be_be(
        const float *a, size_t aoffset, const float *b, size_t boffset, size_t length)
{
    return DotProduct<SwappedOrderLoad, SwappedOrderLoad>(a, aoffset, b, boffset, length);
}

HWY_FLATTEN float euclidean_f32_be_be(
        const float *a, size_t aoffset, const float *b, size_t boffset, size_t length)
{
    return L2SquareDistance<SwappedOrderLoad, SwappedOrderLoad>(a, aoffset, b, boffset, length);
}

// =============================================================================
// Two targets against one query, both scores returned packed in one uint64
// =============================================================================
//
// score(q, t0) in the low 32 bits and score(q, t1) in the high 32 bits, BIT-IDENTICAL to the single-pair kernels
// above: each target keeps its own accumulators, updated in the same order and over the same elements as
// DotProductImpl / L2SquareDistanceImpl / CosineDistanceImpl, then combined and reduced the same way. Only the loads
// of q are shared, which changes no arithmetic. Graph search and construction score a node's neighbors in bulk
// (BulkScoring); reading two targets per pass keeps two memory streams and two accumulation chains in flight.
//
// Why two targets, and why the scores come back packed in a uint64_t
// ------------------------------------------------------------------
// The limit is on the Java side of the call. For each signature the JDK generates a downcall stub (Java bytecode
// that checks and unpacks each MemorySegment argument), and it grows by roughly 100 bytes per pointer argument. C2
// inlines a hot method only up to FreqInlineSize (325 bytes). When the stub inlines, the heap segments the Java side
// wraps around its float[]s (MemorySegment.ofArray) are scalar-replaced and cost nothing; when it does not, they are
// allocated on every call. Three pointers (q, t0, t1) keep the stub under the limit (319 bytes on JDK 22); an output
// array would be a fourth (408 bytes), and four targets with an output array need six (600 bytes). Neither inlines,
// and a four-target kernel measured slower end to end than this one for that reason, though its arithmetic is faster.
// Eight accumulators fit in 16 vector registers, so these loops run on every x86 tier, AVX2 included.
//
// A C function returns one value, so the two scores travel as one 64-bit integer, returned in a single register
// (rax / x0) and mapped by FFM to a Java long with no allocation. Returning a struct by value would need a
// SegmentAllocator and a segment to receive it. An integer rather than a double keeps the value plainly as two bit
// fields and its bits untouched between C and Java.
//
// Vectors of 8 floats or fewer go through the single-pair kernels' narrow capped paths.

// One step of the two-target loops: the slice of q at `at` is loaded once and applied to both targets, each into
// its own accumulator. The unrolled loops call it once per strided accumulator, in the order the single-pair kernels
// use. Accumulators are passed by reference rather than kept in an array because Highway vectors are sizeless on
// SVE and cannot be array elements.
template <class LoadT = NativeOrderLoad, class Tag, class V>
HWY_INLINE void DotX2Step(Tag tag, const float *HWY_RESTRICT q, const float *HWY_RESTRICT t0,
                          const float *HWY_RESTRICT t1, size_t at, V &acc0, V &acc1)
{
    const auto vq = hn::LoadU(tag, q + at);
    acc0 = hn::MulAdd(vq, LoadT::LoadU(tag, t0 + at), acc0);
    acc1 = hn::MulAdd(vq, LoadT::LoadU(tag, t1 + at), acc1);
}

// As DotX2Step, accumulating (q - t)^2, with the difference taken as L2SquareDistanceImpl takes it (q minus target).
template <class LoadT = NativeOrderLoad, class Tag, class V>
HWY_INLINE void L2X2Step(Tag tag, const float *HWY_RESTRICT q, const float *HWY_RESTRICT t0,
                         const float *HWY_RESTRICT t1, size_t at, V &acc0, V &acc1)
{
    const auto vq = hn::LoadU(tag, q + at);
    const auto d0 = hn::Sub(vq, LoadT::LoadU(tag, t0 + at));
    const auto d1 = hn::Sub(vq, LoadT::LoadU(tag, t1 + at));
    acc0 = hn::MulAdd(d0, d0, acc0);
    acc1 = hn::MulAdd(d1, d1, acc1);
}

template <class LoadT = NativeOrderLoad, class Tag>
HWY_INLINE void DotProductX2Impl(Tag tag, const float *HWY_RESTRICT q, const float *HWY_RESTRICT t0,
                                 const float *HWY_RESTRICT t1, size_t size, float *HWY_RESTRICT out)
{
    const size_t lanes = hn::Lanes(tag);
    auto a00 = hn::Zero(tag), a01 = hn::Zero(tag), a02 = hn::Zero(tag), a03 = hn::Zero(tag);
    auto a10 = hn::Zero(tag), a11 = hn::Zero(tag), a12 = hn::Zero(tag), a13 = hn::Zero(tag);
    size_t ii = 0;
    for (; ii + 4 * lanes <= size; ii += 4 * lanes) {
        DotX2Step<LoadT>(tag, q, t0, t1, ii + 0 * lanes, a00, a10);
        DotX2Step<LoadT>(tag, q, t0, t1, ii + 1 * lanes, a01, a11);
        DotX2Step<LoadT>(tag, q, t0, t1, ii + 2 * lanes, a02, a12);
        DotX2Step<LoadT>(tag, q, t0, t1, ii + 3 * lanes, a03, a13);
    }
    auto acc0 = hn::Add(hn::Add(a00, a01), hn::Add(a02, a03));
    auto acc1 = hn::Add(hn::Add(a10, a11), hn::Add(a12, a13));
    for (; ii + lanes <= size; ii += lanes) {
        DotX2Step<LoadT>(tag, q, t0, t1, ii, acc0, acc1);
    }
    if (ii < size) {
        const size_t rem = size - ii;
        const auto vq = hn::LoadN(tag, q + ii, rem);
        acc0 = hn::MulAdd(vq, LoadT::LoadN(tag, t0 + ii, rem), acc0);
        acc1 = hn::MulAdd(vq, LoadT::LoadN(tag, t1 + ii, rem), acc1);
    }
    out[0] = hn::ReduceSum(tag, acc0);
    out[1] = hn::ReduceSum(tag, acc1);
}

template <class LoadT = NativeOrderLoad, class Tag>
HWY_INLINE void L2SquareDistanceX2Impl(Tag tag, const float *HWY_RESTRICT q, const float *HWY_RESTRICT t0,
                                       const float *HWY_RESTRICT t1, size_t size, float *HWY_RESTRICT out)
{
    const size_t lanes = hn::Lanes(tag);
    auto a00 = hn::Zero(tag), a01 = hn::Zero(tag), a02 = hn::Zero(tag), a03 = hn::Zero(tag);
    auto a10 = hn::Zero(tag), a11 = hn::Zero(tag), a12 = hn::Zero(tag), a13 = hn::Zero(tag);
    size_t ii = 0;
    for (; ii + 4 * lanes <= size; ii += 4 * lanes) {
        L2X2Step<LoadT>(tag, q, t0, t1, ii + 0 * lanes, a00, a10);
        L2X2Step<LoadT>(tag, q, t0, t1, ii + 1 * lanes, a01, a11);
        L2X2Step<LoadT>(tag, q, t0, t1, ii + 2 * lanes, a02, a12);
        L2X2Step<LoadT>(tag, q, t0, t1, ii + 3 * lanes, a03, a13);
    }
    auto acc0 = hn::Add(hn::Add(a00, a01), hn::Add(a02, a03));
    auto acc1 = hn::Add(hn::Add(a10, a11), hn::Add(a12, a13));
    for (; ii + lanes <= size; ii += lanes) {
        L2X2Step<LoadT>(tag, q, t0, t1, ii, acc0, acc1);
    }
    if (ii < size) {
        const size_t rem = size - ii;
        const auto vq = hn::LoadN(tag, q + ii, rem);
        const auto d0 = hn::Sub(vq, LoadT::LoadN(tag, t0 + ii, rem));
        const auto d1 = hn::Sub(vq, LoadT::LoadN(tag, t1 + ii, rem));
        acc0 = hn::MulAdd(d0, d0, acc0);
        acc1 = hn::MulAdd(d1, d1, acc1);
    }
    out[0] = hn::ReduceSum(tag, acc0);
    out[1] = hn::ReduceSum(tag, acc1);
}

template <class LoadT = NativeOrderLoad, class Tag>
HWY_INLINE void CosineDistanceX2Impl(Tag tag, const float *HWY_RESTRICT q, const float *HWY_RESTRICT t0,
                                     const float *HWY_RESTRICT t1, size_t size, float *HWY_RESTRICT out)
{
    const size_t lanes = hn::Lanes(tag);
    auto sum_aa = hn::Zero(tag);
    auto ab0 = hn::Zero(tag), ab1 = hn::Zero(tag), bb0 = hn::Zero(tag), bb1 = hn::Zero(tag);
    size_t ii = 0;
    for (; ii + lanes <= size; ii += lanes) {
        const auto va = hn::LoadU(tag, q + ii);
        const auto v0 = LoadT::LoadU(tag, t0 + ii);
        const auto v1 = LoadT::LoadU(tag, t1 + ii);
        sum_aa = hn::MulAdd(va, va, sum_aa);
        ab0 = hn::MulAdd(va, v0, ab0); bb0 = hn::MulAdd(v0, v0, bb0);
        ab1 = hn::MulAdd(va, v1, ab1); bb1 = hn::MulAdd(v1, v1, bb1);
    }
    if (ii < size) {
        const size_t rem = size - ii;
        const auto va = hn::LoadN(tag, q + ii, rem);
        const auto v0 = LoadT::LoadN(tag, t0 + ii, rem);
        const auto v1 = LoadT::LoadN(tag, t1 + ii, rem);
        sum_aa = hn::MulAdd(va, va, sum_aa);
        ab0 = hn::MulAdd(va, v0, ab0); bb0 = hn::MulAdd(v0, v0, bb0);
        ab1 = hn::MulAdd(va, v1, ab1); bb1 = hn::MulAdd(v1, v1, bb1);
    }
    const float aa = hn::ReduceSum(tag, sum_aa);
    out[0] = hn::ReduceSum(tag, ab0) / sqrtf(aa * hn::ReduceSum(tag, bb0));
    out[1] = hn::ReduceSum(tag, ab1) / sqrtf(aa * hn::ReduceSum(tag, bb1));
}

// The raw bits of s[0] in the low 32 bits and of s[1] in the high 32 bits (copied, not converted, so every float,
// NaN payloads and -0.0 included, reaches Java unchanged). Unsigned, so the shift by 32 is well defined. Java's
// NativeVectorUtilSupport.unpack reverses this with Float.intBitsToFloat.
static inline uint64_t PackTwoScores(const float *s)
{
    uint32_t lo, hi;
    memcpy(&lo, &s[0], sizeof(lo));
    memcpy(&hi, &s[1], sizeof(hi));
    return (uint64_t) lo | ((uint64_t) hi << 32);
}

HWY_FLATTEN uint64_t dot_product_f32_x2(const float *q, const float *t0, const float *t1, size_t length)
{
    float s[2];
    if (length > 8) {
        DotProductX2Impl(hn::ScalableTag<float>{}, q, t0, t1, length, s);
    } else {
        s[0] = DotProduct(q, 0, t0, 0, length);
        s[1] = DotProduct(q, 0, t1, 0, length);
    }
    return PackTwoScores(s);
}

HWY_FLATTEN uint64_t euclidean_f32_x2(const float *q, const float *t0, const float *t1, size_t length)
{
    float s[2];
    if (length > 8) {
        L2SquareDistanceX2Impl(hn::ScalableTag<float>{}, q, t0, t1, length, s);
    } else {
        s[0] = L2SquareDistance(q, 0, t0, 0, length);
        s[1] = L2SquareDistance(q, 0, t1, 0, length);
    }
    return PackTwoScores(s);
}

HWY_FLATTEN uint64_t cosine_f32_x2(const float *q, const float *t0, const float *t1, size_t length)
{
    float s[2];
    if (length > 8) {
        CosineDistanceX2Impl(hn::ScalableTag<float>{}, q, t0, t1, length, s);
    } else {
        s[0] = CosineDistance(q, 0, t0, 0, length);
        s[1] = CosineDistance(q, 0, t1, 0, length);
    }
    return PackTwoScores(s);
}

// The three kernels above for targets stored big-endian, at any address: the same templates, with each lane's bytes
// reversed in the load. Little-endian targets use the kernels above directly.

HWY_FLATTEN uint64_t dot_product_f32_x2_be(const float *q, const float *t0, const float *t1, size_t length)
{
    float s[2];
    if (length > 8) {
        DotProductX2Impl<SwappedOrderLoad>(hn::ScalableTag<float>{}, q, t0, t1, length, s);
    } else {
        s[0] = DotProduct<SwappedOrderLoad>(q, 0, t0, 0, length);
        s[1] = DotProduct<SwappedOrderLoad>(q, 0, t1, 0, length);
    }
    return PackTwoScores(s);
}

HWY_FLATTEN uint64_t euclidean_f32_x2_be(const float *q, const float *t0, const float *t1, size_t length)
{
    float s[2];
    if (length > 8) {
        L2SquareDistanceX2Impl<SwappedOrderLoad>(hn::ScalableTag<float>{}, q, t0, t1, length, s);
    } else {
        s[0] = L2SquareDistance<SwappedOrderLoad>(q, 0, t0, 0, length);
        s[1] = L2SquareDistance<SwappedOrderLoad>(q, 0, t1, 0, length);
    }
    return PackTwoScores(s);
}

HWY_FLATTEN uint64_t cosine_f32_x2_be(const float *q, const float *t0, const float *t1, size_t length)
{
    float s[2];
    if (length > 8) {
        CosineDistanceX2Impl<SwappedOrderLoad>(hn::ScalableTag<float>{}, q, t0, t1, length, s);
    } else {
        s[0] = CosineDistance<SwappedOrderLoad>(q, 0, t0, 0, length);
        s[1] = CosineDistance<SwappedOrderLoad>(q, 0, t1, 0, length);
    }
    return PackTwoScores(s);
}

// Keep the centroid scan native so even tiny PQ subvectors need only one downcall.
// Reuse exactly the single-distance kernel and strict comparison: neither the
// reduction order nor first-centroid tie handling changes.
HWY_FLATTEN int closest_centroid_f32(const float *point, size_t pointOffset,
                                    const float *centroids, int centroidCount,
                                    size_t dimension)
{
    float minDistance = FLT_MAX;
    int nearest = 0;
    for (int i = 0; i < centroidCount; ++i) {
        float distance = L2SquareDistance(point, pointOffset, centroids,
                                          static_cast<size_t>(i) * dimension, dimension);
        if (distance < minDistance) {
            minDistance = distance;
            nearest = i;
        }
    }
    return nearest;
}

// =============================================================================
// Element-wise in-place arithmetic and reduction kernels
// =============================================================================
//
// rename-registers: extra GCC register-renaming pass that breaks false WAR/WAW
//   hazards between short-lived zmm values, enabling more ILP in the SIMD loops.
// #pragma GCC unroll 4: unroll by 4 to hide the 4-cycle FMA latency and keep
//   both AVX-512 FMA ports saturated across independent load–op–store chains.
//
// Clang does not support the GCC "rename-registers" optimisation attribute and
// warns on unknown attributes, so we suppress it on Clang builds.
#ifdef __clang__
#  define JV_RENAME_REGS
#else
#  define JV_RENAME_REGS __attribute__((optimize("rename-registers")))
#endif

JV_RENAME_REGS
HWY_FLATTEN void add_in_place_f32(float *HWY_RESTRICT v1,
                                   const float *HWY_RESTRICT v2,
                                   size_t length)
{
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
    size_t i = 0;
#pragma GCC unroll 4
    for (; i + lanes <= length; i += lanes) {
        auto a = hn::LoadU(d, v1 + i);
        auto b = hn::LoadU(d, v2 + i);
        hn::StoreU(hn::Add(a, b), d, v1 + i);
    }
    if (i < length) {
        const size_t rem = length - i;
        auto a = hn::LoadN(d, v1 + i, rem);
        auto b = hn::LoadN(d, v2 + i, rem);
        hn::StoreN(hn::Add(a, b), d, v1 + i, rem);
    }
}

JV_RENAME_REGS
HWY_FLATTEN void add_scalar_in_place_f32(float *HWY_RESTRICT v1,
                                          float value,
                                          size_t length)
{
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
    const auto vval = hn::Set(d, value);
    size_t i = 0;
#pragma GCC unroll 4
    for (; i + lanes <= length; i += lanes) {
        auto a = hn::LoadU(d, v1 + i);
        hn::StoreU(hn::Add(a, vval), d, v1 + i);
    }
    if (i < length) {
        const size_t rem = length - i;
        auto a = hn::LoadN(d, v1 + i, rem);
        hn::StoreN(hn::Add(a, vval), d, v1 + i, rem);
    }
}

JV_RENAME_REGS
HWY_FLATTEN void sub_in_place_f32(float *HWY_RESTRICT v1,
                                   const float *HWY_RESTRICT v2,
                                   size_t length)
{
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
    size_t i = 0;
#pragma GCC unroll 4
    for (; i + lanes <= length; i += lanes) {
        auto a = hn::LoadU(d, v1 + i);
        auto b = hn::LoadU(d, v2 + i);
        hn::StoreU(hn::Sub(a, b), d, v1 + i);
    }
    if (i < length) {
        const size_t rem = length - i;
        auto a = hn::LoadN(d, v1 + i, rem);
        auto b = hn::LoadN(d, v2 + i, rem);
        hn::StoreN(hn::Sub(a, b), d, v1 + i, rem);
    }
}

JV_RENAME_REGS
HWY_FLATTEN void sub_scalar_in_place_f32(float *HWY_RESTRICT v1,
                                          float value,
                                          size_t length)
{
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
    const auto vval = hn::Set(d, value);
    size_t i = 0;
#pragma GCC unroll 4
    for (; i + lanes <= length; i += lanes) {
        auto a = hn::LoadU(d, v1 + i);
        hn::StoreU(hn::Sub(a, vval), d, v1 + i);
    }
    if (i < length) {
        const size_t rem = length - i;
        auto a = hn::LoadN(d, v1 + i, rem);
        hn::StoreN(hn::Sub(a, vval), d, v1 + i, rem);
    }
}

JV_RENAME_REGS
HWY_FLATTEN void sub_f32(const float *HWY_RESTRICT a, size_t aoffset,
                         const float *HWY_RESTRICT b, size_t boffset,
                         float *HWY_RESTRICT res, size_t length)
{
    a += aoffset;
    b += boffset;
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
    size_t i = 0;
#pragma GCC unroll 4
    for (; i + lanes <= length; i += lanes) {
        auto va = hn::LoadU(d, a + i);
        auto vb = hn::LoadU(d, b + i);
        hn::StoreU(hn::Sub(va, vb), d, res + i);
    }
    if (i < length) {
        const size_t rem = length - i;
        auto va = hn::LoadN(d, a + i, rem);
        auto vb = hn::LoadN(d, b + i, rem);
        hn::StoreN(hn::Sub(va, vb), d, res + i, rem);
    }
}

JV_RENAME_REGS
HWY_FLATTEN void sub_scalar_f32(const float *HWY_RESTRICT a, size_t aoffset,
                                float value,
                                float *HWY_RESTRICT res, size_t length)
{
    a += aoffset;
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
    const auto vval = hn::Set(d, value);
    size_t i = 0;
#pragma GCC unroll 4
    for (; i + lanes <= length; i += lanes) {
        auto va = hn::LoadU(d, a + i);
        hn::StoreU(hn::Sub(va, vval), d, res + i);
    }
    if (i < length) {
        const size_t rem = length - i;
        auto va = hn::LoadN(d, a + i, rem);
        hn::StoreN(hn::Sub(va, vval), d, res + i, rem);
    }
}

JV_RENAME_REGS
HWY_FLATTEN void scale_f32(float *HWY_RESTRICT v,
                           float multiplier,
                           size_t length)
{
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
#if JV_ARCH_X86_64
    if (lanes == 16 && length >= 512 && (reinterpret_cast<uintptr_t>(v) & 63) != 0) {
        // Align long AVX-512 loops to avoid splitting every access across cache lines.
        const size_t prefix = (64 - (reinterpret_cast<uintptr_t>(v) & 63)) / sizeof(float);
        for (size_t p = 0; p < prefix; ++p) v[p] *= multiplier;
        v += prefix;
        length -= prefix;
    }
#endif
    const auto vmult = hn::Set(d, multiplier);
    size_t i = 0;
#pragma GCC unroll 4
    for (; i + lanes <= length; i += lanes) {
        auto a = hn::LoadU(d, v + i);
        hn::StoreU(hn::Mul(a, vmult), d, v + i);
    }
    if (i < length) {
        const size_t rem = length - i;
        auto a = hn::LoadN(d, v + i, rem);
        hn::StoreN(hn::Mul(a, vmult), d, v + i, rem);
    }
}

// Normalize into the final centroid region without a copied Java vector.
HWY_FLATTEN void scale_to_f32(const float *source, float *destination,
                              size_t destinationOffset, float multiplier, size_t length)
{
    destination += destinationOffset;
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
    const auto factor = hn::Set(d, multiplier);
    size_t i = 0;
    for (; i + lanes <= length; i += lanes) {
        hn::StoreU(hn::Mul(hn::LoadU(d, source + i), factor), d, destination + i);
    }
    if (i < length) {
        const size_t remaining = length - i;
        hn::StoreN(hn::Mul(hn::LoadN(d, source + i, remaining), factor), d,
                   destination + i, remaining);
    }
}

// Load each point chunk once while updating disjoint old/new cluster sums.
// Each coordinate still performs exactly one subtraction and one addition.
template<class D>
HWY_INLINE void SubtractAddInPlaceImpl(D d, float *HWY_RESTRICT oldSum,
                                       float *HWY_RESTRICT newSum,
                                       const float *HWY_RESTRICT point, size_t length)
{
    const size_t lanes = hn::Lanes(d);
    size_t i = 0;
    for (; i + lanes <= length; i += lanes) {
        const auto value = hn::LoadU(d, point + i);
        const auto oldValue = hn::Sub(hn::LoadU(d, oldSum + i), value);
        const auto newValue = hn::Add(hn::LoadU(d, newSum + i), value);
        hn::StoreU(oldValue, d, oldSum + i);
        hn::StoreU(newValue, d, newSum + i);
    }
    if (i < length) {
        const size_t remaining = length - i;
        const auto value = hn::LoadN(d, point + i, remaining);
        const auto oldValue = hn::Sub(hn::LoadN(d, oldSum + i, remaining), value);
        const auto newValue = hn::Add(hn::LoadN(d, newSum + i, remaining), value);
        hn::StoreN(oldValue, d, oldSum + i, remaining);
        hn::StoreN(newValue, d, newSum + i, remaining);
    }
}

HWY_FLATTEN void subtract_add_in_place_f32(float *oldSum, float *newSum,
                                          const float *point, size_t length)
{
#if HWY_MAX_BYTES > 16
    if (length <= 4) {
        SubtractAddInPlaceImpl(HWY_CAPPED(float, 4){}, oldSum, newSum, point, length);
        return;
    }
#if HWY_MAX_BYTES > 32
    if (length <= 8) {
        SubtractAddInPlaceImpl(HWY_CAPPED(float, 8){}, oldSum, newSum, point, length);
        return;
    }
#endif
#endif
    SubtractAddInPlaceImpl(hn::ScalableTag<float>{}, oldSum, newSum, point, length);
}


JV_RENAME_REGS
HWY_FLATTEN float max_f32(const float *HWY_RESTRICT v, size_t length)
{
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
    auto accum = hn::Set(d, -FLT_MAX);
    size_t i = 0;
#pragma GCC unroll 4
    for (; i + lanes <= length; i += lanes) {
        accum = hn::Max(accum, hn::LoadU(d, v + i));
    }
    float result = hn::ReduceMax(d, accum);
    for (; i < length; i++) {
        if (v[i] > result) result = v[i];
    }
    return result;
}

JV_RENAME_REGS
HWY_FLATTEN float min_f32(const float *HWY_RESTRICT v, size_t length)
{
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
    auto accum = hn::Set(d, FLT_MAX);
    // Highway Min/ReduceMin do not guarantee Java's NaN and signed-zero rules.
    auto nan = hn::MaskFalse(d);
    auto negative_zero = hn::MaskFalse(d);
    size_t i = 0;
#pragma GCC unroll 4
    for (; i + lanes <= length; i += lanes) {
        auto values = hn::LoadU(d, v + i);
        nan = hn::Or(nan, hn::IsNaN(values));
        negative_zero = hn::Or(negative_zero,
                hn::And(hn::Eq(values, hn::Zero(d)), hn::IsNegative(values)));
        accum = hn::Min(accum, values);
    }
    if (!hn::AllFalse(d, nan)) return NAN;
    float result = hn::ReduceMin(d, accum);
    if (result == 0.0f && !hn::AllFalse(d, negative_zero)) result = -0.0f;
    for (; i < length; i++) {
        const float value = v[i];
        if (isnan(value)) return value;
        if (value < result || (value == 0.0f && result == 0.0f && signbit(value))) {
            result = value;
        }
    }
    return result;
}

JV_RENAME_REGS
HWY_FLATTEN void min_in_place_f32(float *HWY_RESTRICT v1,
                                   const float *HWY_RESTRICT v2,
                                   size_t length)
{
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
    size_t i = 0;
#pragma GCC unroll 4
    for (; i + lanes <= length; i += lanes) {
        auto a = hn::LoadU(d, v1 + i);
        auto b = hn::LoadU(d, v2 + i);
        hn::StoreU(hn::Min(a, b), d, v1 + i);
    }
    if (i < length) {
        const size_t rem = length - i;
        auto a = hn::LoadN(d, v1 + i, rem);
        auto b = hn::LoadN(d, v2 + i, rem);
        hn::StoreN(hn::Min(a, b), d, v1 + i, rem);
    }
}

JV_RENAME_REGS
HWY_FLATTEN float sum_f32(const float *HWY_RESTRICT v, size_t length)
{
    hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);
    auto accum = hn::Zero(d);
    size_t i = 0;
#pragma GCC unroll 4
    for (; i + lanes <= length; i += lanes) {
        accum = hn::Add(accum, hn::LoadU(d, v + i));
    }
    float result = hn::ReduceSum(d, accum);
    for (; i < length; i++) {
        result += v[i];
    }
    return result;
}

// =============================================================================
// PQ kernels
// =============================================================================

enum class DistanceType { DotProduct, Euclidean };

// Computes the per-element score vector for a single SIMD register pair (c, qq).
// For DotProduct: score[ii] = c[ii] * qq[ii]
// For Euclidean:  score[ii] = (c[ii] - qq[ii])^2
template <DistanceType DT, class D>
HWY_INLINE hn::Vec<D> partial_sum_score(const hn::Vec<D> &c,
                                        const hn::Vec<D> &qq)
{
    if constexpr (DT == DistanceType::DotProduct) { return hn::Mul(c, qq); }
    else if constexpr (DT == DistanceType::Euclidean) {
        const hn::Vec<D> diff = hn::Sub(c, qq);
        return hn::Mul(diff, diff);
    }
    else {
        static_assert(DT == DistanceType::DotProduct
                              || DT == DistanceType::Euclidean,
                      "Unsupported DistanceType");
        // Unreachable, but silences compiler warnings about missing return.
        return hn::Zero(c);
    }
}

// Scalar fallback: returns dot_product_f32 or euclidean_f32 depending on DT.
template <DistanceType DT>
HWY_INLINE float distance_func(const float *codebook,
                               int clusterOffset,
                               const float *query,
                               int queryOffset,
                               size_t size)
{
    if constexpr (DT == DistanceType::DotProduct)
        return DotProduct(codebook, clusterOffset, query, queryOffset, size);
    else
        return L2SquareDistance(
                codebook, clusterOffset, query, queryOffset, size);
}

template <DistanceType DT>
// HWY_RESTRICT on codebook and query informs the compiler that writes to
// partialSums cannot alias either read-only input, so it need not reload
// codebook/query values after each store to partialSums.
HWY_INLINE void calculate_partial_sums_f32(const float *HWY_RESTRICT codebook,
                                           int codebookIndex,
                                           size_t size,
                                           int clusterCount,
                                           const float *HWY_RESTRICT query,
                                           int queryOffset,
                                           float *HWY_RESTRICT partialSums)
{
    int codebookBase = codebookIndex * clusterCount;
    int ii = 0;

#if !HWY_HAVE_SCALABLE
    // Fixed-width ISAs (x86, NEON): MaxLanes is a compile-time constant so
    // centroids_per_iter and the horizontal-reduction shuffles are valid.
    using FloatTag = hn::ScalableTag<float>;
    FloatTag tag;
    constexpr size_t kMaxLanes = hn::MaxLanes(tag);
    alignas(64) float tmp[kMaxLanes];

    if constexpr (kMaxLanes >= 2) {
        if (size == 2) {
            float qtmp[4] = {query[queryOffset],
                             query[queryOffset + 1],
                             query[queryOffset],
                             query[queryOffset + 1]};
            hn::Vec<FloatTag> queryVec = BroadcastDup128(tag, qtmp);
            constexpr int centroids_per_iter = static_cast<int>(kMaxLanes / 2);

            for (; ii + centroids_per_iter <= clusterCount;
                 ii += centroids_per_iter) {
                const float *cptr = codebook + ii * 2;
                hn::Vec<FloatTag> centroidVec = hn::LoadU(tag, cptr);
                hn::Vec<FloatTag> score = partial_sum_score<DT, FloatTag>(
                        centroidVec, queryVec);
                hn::Vec<FloatTag> swapped = hn::Shuffle2301(score);
                hn::Vec<FloatTag> sum = hn::Add(score, swapped);
                hn::StoreU(sum, tag, tmp);
#pragma GCC unroll 8
                for (int jj = 0; jj < centroids_per_iter; ++jj) {
                    partialSums[codebookBase + ii + jj] = tmp[jj * 2];
                }
            }
        }
    }
    if constexpr (kMaxLanes >= 4) {
        if (size == 4) {
            constexpr int centroids_per_iter = static_cast<int>(kMaxLanes / 4);
            hn::Vec<FloatTag> queryVec
                    = BroadcastDup128(tag, query + queryOffset);

            for (; ii + centroids_per_iter <= clusterCount;
                 ii += centroids_per_iter) {
                const float *cptr = codebook + ii * size;
                hn::Vec<FloatTag> centroidVec = hn::LoadU(tag, cptr);
                hn::Vec<FloatTag> sum = partial_sum_score<DT, FloatTag>(
                        centroidVec, queryVec);
                hn::Vec<FloatTag> temp = hn::Shuffle2301(sum);
                sum = hn::Add(sum, temp);
                temp = hn::Shuffle1032(sum);
                sum = hn::Add(sum, temp);
                hn::StoreU(sum, tag, tmp);
#pragma GCC unroll 4
                for (int jj = 0; jj < centroids_per_iter; ++jj) {
                    partialSums[codebookBase + ii + jj] = tmp[jj * 4];
                }
            }
        }
    }
    if constexpr (kMaxLanes >= 8) {
        if (size == 8) {
            hn::Vec<FloatTag> queryVec = LoadDup256(tag, query + queryOffset);
            constexpr int centroids_per_iter = static_cast<int>(kMaxLanes / 8);

            for (; ii + centroids_per_iter <= clusterCount;
                 ii += centroids_per_iter) {
                const float *cptr = codebook + ii * size;
                hn::Vec<FloatTag> centroidVec = hn::LoadU(tag, cptr);
                hn::Vec<FloatTag> sum = partial_sum_score<DT, FloatTag>(
                        centroidVec, queryVec);
                hn::Vec<FloatTag> temp = hn::SwapAdjacentBlocks(sum);
                sum = hn::Add(sum, temp);
                temp = hn::Shuffle1032(sum);
                sum = hn::Add(sum, temp);
                temp = hn::Shuffle2301(sum);
                sum = hn::Add(sum, temp);
                hn::StoreU(sum, tag, tmp);
#pragma GCC unroll 2
                for (int jj = 0; jj < centroids_per_iter; ++jj) {
                    partialSums[codebookBase + ii + jj] = tmp[jj * 8];
                }
            }
        }
    }
    if constexpr (kMaxLanes == 16) {
        if (size == 16) {
            const hn::Vec<FloatTag> queryVec
                    = hn::LoadU(tag, query + queryOffset);
            for (; ii < clusterCount; ++ii) {
                const hn::Vec<FloatTag> centroidVec
                        = hn::LoadU(tag, codebook + ii * size);
                partialSums[codebookBase + ii] = hn::ReduceSum(
                        tag,
                        partial_sum_score<DT, FloatTag>(centroidVec, queryVec));
            }
        }
    }
#endif  // !HWY_HAVE_SCALABLE

    for (; ii < clusterCount; ii++) {
        partialSums[codebookBase + ii] = distance_func<DT>(
                codebook, ii * size, query, queryOffset, size);
    }
}

// HWY_RESTRICT is not needed here: `data` (float*) and `baseOffsets` (unsigned char*)
// have different types, so the compiler already treats them as non-aliasing under
// C++ strict-aliasing rules. Neither pointer is written through, so there are no
// stores that could force a reload of the other.

// Inner kernel templated on the Highway tag type so it works for both the
// full-width ScalableTag path and the capped HWY_CAPPED fast paths.
// gatherIndices[k] = (ii + k) * dataBase + baseOffsets[ii + k]
template <class FloatTag>
HWY_INLINE float AssembleAndSumImpl(
        const float         *HWY_RESTRICT data,
        int                  dataBase,
        const uint8_t       *HWY_RESTRICT baseOffsets,
        size_t               baseOffsetsLength,
        FloatTag             floatTag)
{
    const hn::RebindToSigned<FloatTag>                  int32Tag;
    const hn::Rebind<uint16_t, hn::RebindToSigned<FloatTag>> uint16Tag;
    const hn::Rebind<uint8_t,  hn::RebindToSigned<FloatTag>> uint8Tag;
    const size_t lanes = hn::Lanes(floatTag);

    // Precompute scaleVec = [0, db, 2*db, ..., (lanes-1)*db] once.
    // This eliminates a 512-bit VPMULLD on every iteration; the per-iteration
    // base (ii*dataBase) is a scalar that the compiler strength-reduces to an add.
    const auto scaleVec = hn::Mul(hn::Iota(int32Tag, 0),
                                  hn::Set(int32Tag, dataBase));
    auto sumVec = hn::Zero(floatTag);

    size_t ii = 0;
    for (; ii + lanes <= baseOffsetsLength; ii += lanes) {
        // Load `lanes` bytes and zero-extend to i32 via u8→u16→i32.
        const auto offsetVec = hn::PromoteTo(int32Tag,
                                   hn::PromoteTo(uint16Tag,
                                       hn::LoadU(uint8Tag, baseOffsets + ii)));
        const auto base = hn::Set(int32Tag,
                                  static_cast<int32_t>(ii * static_cast<size_t>(dataBase)));
        sumVec = hn::Add(sumVec, hn::GatherIndex(floatTag, data,
                             hn::Add(hn::Add(base, scaleVec), offsetVec)));
    }

    float res = hn::ReduceSum(floatTag, sumVec);
    for (; ii < baseOffsetsLength; ii++) {
        res += data[dataBase * ii + baseOffsets[ii]];
    }
    return res;
}

HWY_FLATTEN float assemble_and_sum_f32(const float *data,
                                           int dataBase,
                                           const unsigned char *baseOffsets,
                                           int baseOffsetsOffset,
                                           size_t baseOffsetsLength)
{
    baseOffsets += baseOffsetsOffset;

#if HWY_MAX_BYTES > 16
    if (baseOffsetsLength <= 4) {
        return AssembleAndSumImpl(data, dataBase, baseOffsets, baseOffsetsLength,
                                  HWY_CAPPED(float, 4){});
    }
#if HWY_MAX_BYTES > 32
    if (baseOffsetsLength <= 8) {
        return AssembleAndSumImpl(data, dataBase, baseOffsets, baseOffsetsLength,
                                  HWY_CAPPED(float, 8){});
    }
#endif
#endif

    return AssembleAndSumImpl(data, dataBase, baseOffsets, baseOffsetsLength,
                              hn::ScalableTag<float>{});
}

// Inner kernel for the triangular-table PQ gather, templated on the Highway tag
// type so it works for both the full-width ScalableTag path and HWY_CAPPED fast paths.
// gatherIndex[j] = laneIdx[j]*blockSize + triangularIndex(c1[j], c2[j])
template <class FloatTag>
HWY_INLINE float AssembleAndSumPQImpl(
        const float    *HWY_RESTRICT data,
        size_t          subspaceCount,
        const uint8_t  *HWY_RESTRICT baseOffsets1,
        const uint8_t  *HWY_RESTRICT baseOffsets2,
        int             k,
        int             blockSize,
        FloatTag        d_f)
{
    const hn::RebindToSigned<FloatTag>                       d_i;
    const hn::Rebind<uint16_t, hn::RebindToSigned<FloatTag>> d_u16;
    const hn::Rebind<uint8_t,  hn::RebindToSigned<FloatTag>> d_u8;
    const size_t lanes = hn::Lanes(d_f);

    const auto vk         = hn::Set(d_i, k);
    const auto vBlockSize = hn::Set(d_i, blockSize);
    auto sumVec  = hn::Zero(d_f);

    // Precompute laneIdxScaled = [0, bs, 2*bs, ..., (lanes-1)*bs] and advance
    // it by a fixed increment each iteration.  Replaces Mul(laneIdx, vBlockSize)
    // (VPMULLD, 3-cycle latency on critical path) with VPADDD (1-cycle latency).
    auto laneIdxScaled = hn::Mul(hn::Iota(d_i, 0), vBlockSize);
    const auto laneScaledInc = hn::Set(d_i, static_cast<int32_t>(lanes) * blockSize);

    size_t ii = 0;
    for (; ii + lanes <= subspaceCount; ii += lanes) {
        // Load `lanes` u8 ordinals and zero-extend to i32 via u8→u16→i32.
        const auto c1 = hn::PromoteTo(d_i, hn::PromoteTo(d_u16, hn::LoadU(d_u8, baseOffsets1 + ii)));
        const auto c2 = hn::PromoteTo(d_i, hn::PromoteTo(d_u16, hn::LoadU(d_u8, baseOffsets2 + ii)));
        const auto r  = hn::Min(c1, c2);
        const auto c  = hn::Max(c1, c2);
        // triangular = r*(r-1)/2; always even & non-negative so ShiftRight<1> is exact.
        const auto triangular = hn::ShiftRight<1>(hn::Mul(r, hn::Sub(r, hn::Set(d_i, 1))));
        const auto offsetRow  = hn::Sub(hn::Mul(r, vk), triangular);
        // gatherIndex = laneIdxScaled + offsetRow + (c - r)
        const auto gatherIdx = hn::Add(laneIdxScaled,
                                       hn::Add(offsetRow, hn::Sub(c, r)));
        sumVec       = hn::Add(sumVec, hn::GatherIndex(d_f, data, gatherIdx));
        laneIdxScaled = hn::Add(laneIdxScaled, laneScaledInc);
    }

    float res = hn::ReduceSum(d_f, sumVec);
    for (; ii < subspaceCount; ii++) {
        int c1v = baseOffsets1[ii], c2v = baseOffsets2[ii];
        int r   = c1v < c2v ? c1v : c2v;
        int cv  = c1v > c2v ? c1v : c2v;
        res += data[ii * blockSize + r * k - r * (r - 1) / 2 + (cv - r)];
    }
    return res;
}

// For each of the M subspaces, looks up data[i*blockSize + triangularIndex(c1[i], c2[i])]
// where blockSize = k*(k+1)/2 and triangularIndex(r,c) = r*k - r*(r-1)/2 + (c-r),
// r = min(c1,c2), c = max(c1,c2).  Vectorised via a gather over i32 indices built
// from integer min/max and an arithmetic right-shift for the triangular number.
// On ISAs with >128-bit registers, capped fast-paths are used when subspaceCount
// fits in 4 or 8 lanes to avoid wasting the extra lanes of a wide register.
HWY_FLATTEN float assemble_and_sum_pq_f32(
        const float    *HWY_RESTRICT data,
        size_t          subspaceCount,
        const uint8_t  *HWY_RESTRICT baseOffsets1, int baseOffsetsOffset1,
        const uint8_t  *HWY_RESTRICT baseOffsets2, int baseOffsetsOffset2,
        int             clusterCount)
{
    baseOffsets1 += baseOffsetsOffset1;
    baseOffsets2 += baseOffsetsOffset2;

    const int k         = clusterCount;
    const int blockSize = k * (k + 1) / 2;

#if HWY_MAX_BYTES > 16
    if (subspaceCount <= 4) {
        return AssembleAndSumPQImpl(data, subspaceCount, baseOffsets1, baseOffsets2,
                                    k, blockSize, HWY_CAPPED(float, 4){});
    }
#if HWY_MAX_BYTES > 32
    if (subspaceCount <= 8) {
        return AssembleAndSumPQImpl(data, subspaceCount, baseOffsets1, baseOffsets2,
                                    k, blockSize, HWY_CAPPED(float, 8){});
    }
#endif
#endif

    return AssembleAndSumPQImpl(data, subspaceCount, baseOffsets1, baseOffsets2,
                                k, blockSize, hn::ScalableTag<float>{});
}

// ---------------------------------------------------------------------------
// pq_code_pair_f32: the dot product (dot != 0) or squared distance of the
// vectors two PQ codes encode, read from the codebooks. Every subspace is
// `width` floats (Java pads with zeros) and subspace m starts at
// codebooks + m * clusterCount * width. One loop for every width: registers of
// the largest power of two dividing the width, up to the hardware width, and
// four subspaces at a time with separate totals so the multiply-adds overlap.
// ---------------------------------------------------------------------------
template <bool kDot, class V>
HWY_INLINE void PQPairStep(V x, V y, V &acc)
{
    if constexpr (kDot) {
        acc = hn::MulAdd(x, y, acc);
    } else {
        const auto t = hn::Sub(x, y);
        acc = hn::MulAdd(t, t, acc);
    }
}

template <bool kDot, class D>
HWY_INLINE float PQPairLoop(D d, const float *HWY_RESTRICT cb, size_t stride, size_t width, size_t subspaces,
                            const uint8_t *HWY_RESTRICT c1, const uint8_t *HWY_RESTRICT c2)
{
    const size_t N = hn::Lanes(d);
    auto a0 = hn::Zero(d), a1 = hn::Zero(d), a2 = hn::Zero(d), a3 = hn::Zero(d);
    size_t m = 0;
    for (; m + 4 <= subspaces; m += 4) {
        const float *base = cb + m * stride;
        const float *x0 = base + c1[m] * width, *y0 = base + c2[m] * width;
        base += stride;
        const float *x1 = base + c1[m + 1] * width, *y1 = base + c2[m + 1] * width;
        base += stride;
        const float *x2 = base + c1[m + 2] * width, *y2 = base + c2[m + 2] * width;
        base += stride;
        const float *x3 = base + c1[m + 3] * width, *y3 = base + c2[m + 3] * width;
        for (size_t t = 0; t < width; t += N) {
            PQPairStep<kDot>(hn::LoadU(d, x0 + t), hn::LoadU(d, y0 + t), a0);
            PQPairStep<kDot>(hn::LoadU(d, x1 + t), hn::LoadU(d, y1 + t), a1);
            PQPairStep<kDot>(hn::LoadU(d, x2 + t), hn::LoadU(d, y2 + t), a2);
            PQPairStep<kDot>(hn::LoadU(d, x3 + t), hn::LoadU(d, y3 + t), a3);
        }
    }
    // The last 1-3 subspaces add into a0.
    for (; m < subspaces; m++) {
        const float *x = cb + m * stride + c1[m] * width, *y = cb + m * stride + c2[m] * width;
        for (size_t t = 0; t < width; t += N) PQPairStep<kDot>(hn::LoadU(d, x + t), hn::LoadU(d, y + t), a0);
    }
    return hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
}

template <bool kDot>
HWY_INLINE float PQCodePair(const float *HWY_RESTRICT cb, int k, size_t width, size_t subspaces,
                            const uint8_t *HWY_RESTRICT c1, const uint8_t *HWY_RESTRICT c2)
{
    const size_t stride = static_cast<size_t>(k) * width;
    // width & (0 - width) is the largest power of two that divides width, so registers never cross a centroid.
    const size_t lanes = std::min(hn::Lanes(hn::ScalableTag<float>{}), width & (0 - width));
    // Only the register width differs between branches; the loop is the same.
    if (lanes >= 16) return PQPairLoop<kDot>(HWY_CAPPED(float, 16){}, cb, stride, width, subspaces, c1, c2);
    if (lanes >= 8) return PQPairLoop<kDot>(HWY_CAPPED(float, 8){}, cb, stride, width, subspaces, c1, c2);
    if (lanes >= 4) return PQPairLoop<kDot>(HWY_CAPPED(float, 4){}, cb, stride, width, subspaces, c1, c2);
    if (lanes >= 2) return PQPairLoop<kDot>(HWY_CAPPED(float, 2){}, cb, stride, width, subspaces, c1, c2);
    return PQPairLoop<kDot>(HWY_CAPPED(float, 1){}, cb, stride, width, subspaces, c1, c2);
}

HWY_FLATTEN float pq_code_pair_f32(
        const float    *HWY_RESTRICT codebooks,
        int             clusterCount,
        int             width,
        size_t          subspaceCount,
        const uint8_t  *HWY_RESTRICT code1, int offset1,
        const uint8_t  *HWY_RESTRICT code2, int offset2,
        int             dot)
{
    code1 += offset1;
    code2 += offset2;
    const size_t w = static_cast<size_t>(width);
    return dot ? PQCodePair<true>(codebooks, clusterCount, w, subspaceCount, code1, code2)
               : PQCodePair<false>(codebooks, clusterCount, w, subspaceCount, code1, code2);
}

// HWY_RESTRICT is not needed here: `baseOffsets` (unsigned char*) is a different type
// from `partialSums` and `aMagnitude` (float*), so strict-aliasing already guarantees
// the compiler that writes through one cannot affect loads from the other. All three
// pointers are read-only within the loop, so there are no stores to reason about anyway.
HWY_FLATTEN float
pq_decoded_cosine_similarity_f32(const unsigned char *baseOffsets,
                                     int baseOffsetsOffset,
                                     size_t baseOffsetsLength,
                                     int clusterCount,
                                     const float *partialSums,
                                     const float *aMagnitude,
                                     float bMagnitude)
{
    using FloatTag = hn::ScalableTag<float>;
    using Int32Tag = hn::RebindToSigned<FloatTag>;
    using Uint16Tag = hn::Rebind<uint16_t, Int32Tag>;
    using Uint8Tag = hn::Rebind<uint8_t, Int32Tag>;

    const FloatTag floatTag;
    const Int32Tag int32Tag;
    const Uint16Tag uint16Tag;
    const Uint8Tag uint8Tag;
    const size_t kLanes = hn::Lanes(floatTag);

    baseOffsets += baseOffsetsOffset;

    auto sumVec = hn::Zero(floatTag);
    auto magnitudeVec = hn::Zero(floatTag);

    // Precompute scaleVec = [0, cc, 2*cc, ..., (kLanes-1)*cc] once.
    // Eliminates a 512-bit VPMULLD on every iteration; the per-iteration scalar
    // base (ii*clusterCount) is strength-reduced to an add by the compiler.
    const auto scaleVec = hn::Mul(hn::Iota(int32Tag, 0),
                                  hn::Set(int32Tag, clusterCount));

    size_t ii = 0;
    for (; ii + kLanes <= baseOffsetsLength; ii += kLanes) {
        // Load kLanes bytes and zero-extend to int32 via two PromoteTo steps (u8→u16→i32)
        const auto u8Vec     = hn::LoadU(uint8Tag, baseOffsets + ii);
        const auto u16Vec    = hn::PromoteTo(uint16Tag, u8Vec);
        const auto offsetVec = hn::PromoteTo(int32Tag, u16Vec);

        // gatherIndices[k] = (ii + k) * clusterCount + baseOffsets[ii + k]
        const auto base = hn::Set(int32Tag,
                                  static_cast<int32_t>(ii * static_cast<size_t>(clusterCount)));
        const auto gatherIndices = hn::Add(hn::Add(base, scaleVec), offsetVec);

        sumVec       = hn::Add(sumVec,       hn::GatherIndex(floatTag, partialSums, gatherIndices));
        magnitudeVec = hn::Add(magnitudeVec, hn::GatherIndex(floatTag, aMagnitude,  gatherIndices));
    }

    float sumResult = hn::ReduceSum(floatTag, sumVec);
    float aMagnitudeResult = hn::ReduceSum(floatTag, magnitudeVec);

    // Handle the remaining elements
    for (; ii < baseOffsetsLength; ii++) {
        int offset = clusterCount * static_cast<int>(ii) + baseOffsets[ii];
        sumResult += partialSums[offset];
        aMagnitudeResult += aMagnitude[offset];
    }

    return sumResult / sqrtf(aMagnitudeResult * bMagnitude);
}

HWY_FLATTEN void calculate_partial_sums_dot_f32(const float *codebook,
                                                    int codebookIndex,
                                                    size_t size,
                                                    int clusterCount,
                                                    const float *query,
                                                    int queryOffset,
                                                    float *partialSums)
{
    calculate_partial_sums_f32<DistanceType::DotProduct>(codebook,
                                                         codebookIndex,
                                                         size,
                                                         clusterCount,
                                                         query,
                                                         queryOffset,
                                                         partialSums);
}

HWY_FLATTEN void calculate_partial_sums_euclidean_f32(const float *codebook,
                                                          int codebookIndex,
                                                          size_t size,
                                                          int clusterCount,
                                                          const float *query,
                                                          int queryOffset,
                                                          float *partialSums)
{
    calculate_partial_sums_f32<DistanceType::Euclidean>(codebook,
                                                        codebookIndex,
                                                        size,
                                                        clusterCount,
                                                        query,
                                                        queryOffset,
                                                        partialSums);
}

// Computes partialSums[codebookIndex * clusterCount + i] = dot(centroid_i, centroid_i)
// i.e. the squared L2 norm of each codebook centroid. This is the per-subspace
// contribution to aMagnitude in the PQ cosine similarity formula.
//
// Fast paths for size == 2/4/8/16 pack multiple centroids into one SIMD register
// (kLanes/size per iteration), eliminating the per-centroid ReduceSum overhead.
// They mirror the structure of calculate_partial_sums_f32 but replace the
// centroid×query multiply with centroid×centroid (self-square).
HWY_FLATTEN void calculate_partial_sums_self_magnitude_f32(
        const float *HWY_RESTRICT codebook,
        int codebookIndex,
        size_t size,
        int clusterCount,
        float *HWY_RESTRICT partialSums)
{
    const int codebookBase = codebookIndex * clusterCount;
    using FloatTag = hn::ScalableTag<float>;
    FloatTag tag;
    int ii = 0;

#if !HWY_HAVE_SCALABLE
    // Fixed-width ISAs (x86, NEON): MaxLanes is a compile-time constant so
    // centroids_per_iter and the horizontal-reduction shuffles are valid.
    constexpr size_t kMaxLanes = hn::MaxLanes(tag);
    alignas(64) float tmp[kMaxLanes];

    if constexpr (kMaxLanes >= 2) {
        if (size == 2) {
            constexpr int centroids_per_iter = static_cast<int>(kMaxLanes / 2);

            for (; ii + centroids_per_iter <= clusterCount;
                 ii += centroids_per_iter) {
                const float *cptr = codebook + ii * 2;
                const hn::Vec<FloatTag> cv = hn::LoadU(tag, cptr);
                hn::Vec<FloatTag> sum = hn::Mul(cv, cv);
                hn::Vec<FloatTag> swapped = hn::Shuffle2301(sum);
                sum = hn::Add(sum, swapped);
                hn::StoreU(sum, tag, tmp);
#pragma GCC unroll 8
                for (int jj = 0; jj < centroids_per_iter; ++jj) {
                    partialSums[codebookBase + ii + jj] = tmp[jj * 2];
                }
            }
        }
    }
    if constexpr (kMaxLanes >= 4) {
        if (size == 4) {
            constexpr int centroids_per_iter = static_cast<int>(kMaxLanes / 4);

            for (; ii + centroids_per_iter <= clusterCount;
                 ii += centroids_per_iter) {
                const float *cptr = codebook + ii * size;
                const hn::Vec<FloatTag> cv = hn::LoadU(tag, cptr);
                hn::Vec<FloatTag> sum = hn::Mul(cv, cv);
                hn::Vec<FloatTag> temp = hn::Shuffle2301(sum);
                sum = hn::Add(sum, temp);
                temp = hn::Shuffle1032(sum);
                sum = hn::Add(sum, temp);
                hn::StoreU(sum, tag, tmp);
#pragma GCC unroll 4
                for (int jj = 0; jj < centroids_per_iter; ++jj) {
                    partialSums[codebookBase + ii + jj] = tmp[jj * 4];
                }
            }
        }
    }
    if constexpr (kMaxLanes >= 8) {
        if (size == 8) {
            constexpr int centroids_per_iter = static_cast<int>(kMaxLanes / 8);

            for (; ii + centroids_per_iter <= clusterCount;
                 ii += centroids_per_iter) {
                const float *cptr = codebook + ii * size;
                const hn::Vec<FloatTag> cv = hn::LoadU(tag, cptr);
                hn::Vec<FloatTag> sum = hn::Mul(cv, cv);
                hn::Vec<FloatTag> temp = hn::SwapAdjacentBlocks(sum);
                sum = hn::Add(sum, temp);
                temp = hn::Shuffle1032(sum);
                sum = hn::Add(sum, temp);
                temp = hn::Shuffle2301(sum);
                sum = hn::Add(sum, temp);
                hn::StoreU(sum, tag, tmp);
#pragma GCC unroll 2
                for (int jj = 0; jj < centroids_per_iter; ++jj) {
                    partialSums[codebookBase + ii + jj] = tmp[jj * 8];
                }
            }
        }
    }
    if constexpr (kMaxLanes == 16) {
        if (size == 16) {
            for (; ii < clusterCount; ++ii) {
                const hn::Vec<FloatTag> cv
                        = hn::LoadU(tag, codebook + ii * size);
                partialSums[codebookBase + ii]
                        = hn::ReduceSum(tag, hn::Mul(cv, cv));
            }
        }
    }
#endif  // !HWY_HAVE_SCALABLE

    // General fallback: one centroid at a time, vector-accumulate then reduce.
    const size_t lanes = hn::Lanes(tag);
    for (; ii < clusterCount; ii++) {
        const float *cptr = codebook + ii * size;
        auto accVec = hn::Zero(tag);
        size_t j = 0;
        for (; j + lanes <= size; j += lanes) {
            const auto v = hn::LoadU(tag, cptr + j);
            accVec = hn::MulAdd(v, v, accVec);
        }
        float sum = hn::ReduceSum(tag, accVec);
        for (; j < size; j++) {
            sum += cptr[j] * cptr[j];
        }
        partialSums[codebookBase + ii] = sum;
    }
}

// =============================================================================
// NVQ kernels
// =============================================================================
//
// Bit-manipulation helpers used by all NVQ public kernels:
//
// logisticNQT — approximate sigmoid via IEEE 754 bit tricks (2^x approximation).
// logitNQT    — inverse: fast log2 via exponent extraction.
// Both exploit the float bit layout to avoid transcendental instructions.
//

// logisticNQT: approximate sigmoid using integer bit manipulation.
// Computes an approximation of the logistic function:
//   result ≈ 1 / (1 + exp(-alpha * (v - x0)))
// using the identity sigmoid(x) = 2^x / (2^x + 1) and a fast bit-hack for 2^x:
//   given x = p + f where p is integer and f ∈ [0,1):
//     2^x ≈ reinterpret_float(bits_of((f*0.5+1.0) << 23  +  p << 23))
template <class D>
HWY_INLINE hn::Vec<D> logisticNQT(D d, hn::Vec<D> v, float alpha, float x0)
{
    const hn::RebindToSigned<D> di;

    // temp = alpha * v - alpha * x0
    auto temp = hn::MulAdd(v, hn::Set(d, alpha), hn::Set(d, -alpha * x0));

    // p = (int)(temp + 1) where temp >= 0, else (int)(temp)
    // Mirrors Java: p = (int) floor(temp + 1); truncation == floor for temp >= 0.
    const auto isPositive = hn::Not(hn::IsNegative(temp));
    auto selected = hn::IfThenElse(isPositive,
                                   hn::Add(temp, hn::Set(d, 1.0f)),
                                   temp);
    auto p = hn::ConvertTo(di, selected);  // truncate towards zero

    // e = (float) p
    auto e = hn::ConvertTo(d, p);

    // m = reinterpret_bits((temp - e) * 0.5 + 1.0)
    // (temp - e) is in (-1, 1), so the result is in (0.5, 1.5) — a mantissa value.
    auto m = hn::BitCast(di,
                         hn::MulAdd(hn::Sub(temp, e),
                                    hn::Set(d, 0.5f),
                                    hn::Set(d, 1.0f)));

    // Reconstruct: (m_bits + (p << 23)) reinterpreted as float  =  m_mantissa * 2^p
    auto result = hn::BitCast(d, hn::Add(m, hn::ShiftLeft<23>(p)));

    // Sigmoid: result / (result + 1)
    return hn::Div(result, hn::Add(result, hn::Set(d, 1.0f)));
}

// logitNQT: inverse of logisticNQT — fast log2 via IEEE 754 exponent extraction.
// Computes approximately:
//   inverseAlpha * (log2(v / (1-v)) - 1) + x0
// The "-1" offset comes from subtracting 128 instead of 127 from the biased exponent,
// matching the Java implementation exactly.
template <class D>
HWY_INLINE hn::Vec<D> logitNQT(D d, hn::Vec<D> v, float inverseAlpha, float x0)
{
    const hn::RebindToSigned<D> di;

    // z = v / (1 - v)
    auto z = hn::Div(v, hn::Sub(hn::Set(d, 1.0f), v));

    // Reinterpret float bits as int32 to extract exponent and mantissa fields.
    auto temp = hn::BitCast(di, z);

    // p = (biased_exponent >> 23) - 128
    // Masking with 0x7f800000 isolates the 8 exponent bits; shifting by 23 places
    // them in the low byte. Subtracting 128 (vs. the standard 127 bias) is intentional
    // and matches the Java source.
    auto p = hn::Sub(hn::ShiftRight<23>(hn::And(temp, hn::Set(di, 0x7f800000))),
                     hn::Set(di, 128));

    // m = reinterpret as float: set exponent to 127 (i.e., 2^0) and keep mantissa
    // → value in [1.0, 2.0)
    auto m = hn::BitCast(d, hn::Add(hn::And(temp, hn::Set(di, 0x007fffff)),
                                    hn::Set(di, 0x3f800000)));

    // return (m + (float)p) * inverseAlpha + x0
    return hn::MulAdd(hn::Add(m, hn::ConvertTo(d, p)),
                      hn::Set(d, inverseAlpha),
                      hn::Set(d, x0));
}

// Single-element wrappers used only for the two setup constants (logisticBias,
// logisticScale) computed at the start of each NVQ kernel.  They delegate to
// the vector templates via CappedTag<float,1> so there is no duplication of
// the bit-manipulation logic.  They are NOT called in any hot loop — all tail
// elements are handled by LoadN + FirstN-masked vector operations below.
static HWY_INLINE float logisticNQT_scalar(float value, float alpha, float x0)
{
    const hn::CappedTag<float, 1> d1;
    return hn::GetLane(logisticNQT(d1, hn::Set(d1, value), alpha, x0));
}

// Public kernels — called from Java via FFI.
//
// All six functions mirror the @Override methods in PanamaVectorUtilSupport.
// They share the same mathematical logic; the Highway vector loops replace the
// Panama FloatVector loops and the scalar tails are identical to the Java ones.
//
// Byte↔float conversion pipeline (mirrors Java nvqDequantize8bit):
//   LoadU(uint8Tag, ptr)   — fill 4N-lane u8 vector from N bytes at ptr
//   PromoteTo(uint16Tag)   — lower N u8s → N u16s (2N-lane vector)
//   PromoteTo(int32Tag)    — lower N u16s → N i32s (N-lane vector)
//   ConvertTo(floatTag)    — i32 → float
//   MulAdd(scale, bias)    — byte * logisticScale + logisticBias
//   logitNQT(...)          — inverse logistic
//
// Float→byte pipeline (nvq_quantize_8bit):
//   logisticNQT(...)       — forward logistic
//   scale and shift
//   ConvertTo(int32) after +0.5  — round toward nearest for positive values
//   Saturating DemoteTo(uint8) + StoreU/StoreN
//
// Cosine packing: nvq_cosine_8bit_packed returns an int64_t whose low 32 bits
// are the IEEE-754 bits of `sum` and whose high 32 bits are `bMagnitude`, so
// the caller can unpack with Float.intBitsToFloat without any heap allocation.
// =============================================================================

HWY_FLATTEN void nvq_quantize_8bit(const float *HWY_RESTRICT vector,
                                   size_t length,
                                   float alpha, float x0,
                                   float minValue, float maxValue,
                                   uint8_t *HWY_RESTRICT destination)
{
    using FloatTag = hn::ScalableTag<float>;
    using Int32Tag = hn::RebindToSigned<FloatTag>;
    FloatTag d_f;
    Int32Tag d_i;
    const size_t kLanes = hn::Lanes(d_f);
    const hn::Rebind<uint8_t, Int32Tag> d_b;

    float delta            = maxValue - minValue;
    float scaledAlpha      = alpha / delta;
    float scaledX0         = x0 * delta;
    float logisticBias     = logisticNQT_scalar(minValue, scaledAlpha, scaledX0);
    float invLogisticScale = 255.0f / (logisticNQT_scalar(maxValue, scaledAlpha, scaledX0) - logisticBias);

    size_t i = 0;
    for (; i + kLanes <= length; i += kLanes) {
        auto arr = hn::LoadU(d_f, vector + i);
        arr = logisticNQT(d_f, arr, scaledAlpha, scaledX0);
        arr = hn::Add(hn::Mul(hn::Sub(arr, hn::Set(d_f, logisticBias)),
                              hn::Set(d_f, invLogisticScale)),
                      hn::Set(d_f, 0.5f));
        auto fi = hn::ConvertTo(d_i, arr);
        hn::StoreU(hn::DemoteTo(d_b, fi), d_b, destination + i);
    }
    // Tail: LoadN zero-pads; StoreN writes only the valid byte lanes.
    const size_t remaining = length - i;
    if (remaining > 0) {
        auto arr = hn::LoadN(d_f, vector + i, remaining);
        arr = logisticNQT(d_f, arr, scaledAlpha, scaledX0);
        arr = hn::Add(hn::Mul(hn::Sub(arr, hn::Set(d_f, logisticBias)),
                              hn::Set(d_f, invLogisticScale)),
                      hn::Set(d_f, 0.5f));
        hn::StoreN(hn::DemoteTo(d_b, hn::ConvertTo(d_i, arr)), d_b, destination + i, remaining);
    }
}

HWY_FLATTEN float nvq_loss(const float *HWY_RESTRICT vector,
                           size_t length,
                           float alpha, float x0,
                           float minValue, float maxValue,
                           int nBits)
{
    using FloatTag = hn::ScalableTag<float>;
    using Int32Tag = hn::RebindToSigned<FloatTag>;
    FloatTag d_f;
    Int32Tag d_i;
    const size_t kLanes = hn::Lanes(d_f);

    int   constant        = (1 << nBits) - 1;
    float delta           = maxValue - minValue;
    float scaledAlpha     = alpha / delta;
    float invScaledAlpha  = delta / alpha;   // 1 / scaledAlpha
    float scaledX0        = x0 * delta;
    float logisticBias    = logisticNQT_scalar(minValue, scaledAlpha, scaledX0);
    float logisticScale   = (logisticNQT_scalar(maxValue, scaledAlpha, scaledX0) - logisticBias) / (float)constant;
    float invLogisticScale = 1.0f / logisticScale;

    auto squaredSum = hn::Zero(d_f);

    size_t i = 0;
    for (; i + kLanes <= length; i += kLanes) {
        auto arr    = hn::LoadU(d_f, vector + i);
        auto recArr = logisticNQT(d_f, arr, scaledAlpha, scaledX0);
        recArr = hn::Mul(hn::Sub(recArr, hn::Set(d_f, logisticBias)),
                         hn::Set(d_f, invLogisticScale));
        // Round to nearest integer (add 0.5, truncate toward zero)
        auto recInt = hn::ConvertTo(d_i, hn::Add(recArr, hn::Set(d_f, 0.5f)));
        recArr = hn::ConvertTo(d_f, recInt);
        recArr = hn::MulAdd(recArr, hn::Set(d_f, logisticScale), hn::Set(d_f, logisticBias));
        recArr = logitNQT(d_f, recArr, invScaledAlpha, scaledX0);
        auto diff = hn::Sub(arr, recArr);
        squaredSum = hn::MulAdd(diff, diff, squaredSum);
    }

    float result = hn::ReduceSum(d_f, squaredSum);

    // Tail: LoadN zero-pads; mask the diff so padding lanes don't contribute.
    const size_t remaining = length - i;
    if (remaining > 0) {
        const auto mask = hn::FirstN(d_f, remaining);
        auto arr    = hn::LoadN(d_f, vector + i, remaining);
        auto recArr = logisticNQT(d_f, arr, scaledAlpha, scaledX0);
        recArr = hn::Mul(hn::Sub(recArr, hn::Set(d_f, logisticBias)),
                         hn::Set(d_f, invLogisticScale));
        auto recInt = hn::ConvertTo(d_i, hn::Add(recArr, hn::Set(d_f, 0.5f)));
        recArr = hn::ConvertTo(d_f, recInt);
        recArr = hn::MulAdd(recArr, hn::Set(d_f, logisticScale), hn::Set(d_f, logisticBias));
        recArr = logitNQT(d_f, recArr, invScaledAlpha, scaledX0);
        auto diff = hn::IfThenElseZero(mask, hn::Sub(arr, recArr));
        result += hn::ReduceSum(d_f, hn::Mul(diff, diff));
    }

    return result;
}

HWY_FLATTEN float nvq_uniform_loss(const float *HWY_RESTRICT vector,
                                   size_t length,
                                   float minValue, float maxValue,
                                   int nBits)
{
    using FloatTag = hn::ScalableTag<float>;
    using Int32Tag = hn::RebindToSigned<FloatTag>;
    FloatTag d_f;
    Int32Tag d_i;
    const size_t kLanes = hn::Lanes(d_f);

    float constant = (float)((1 << nBits) - 1);
    float delta    = maxValue - minValue;

    auto squaredSum = hn::Zero(d_f);

    size_t i = 0;
    for (; i + kLanes <= length; i += kLanes) {
        auto arr    = hn::LoadU(d_f, vector + i);
        auto recArr = hn::Mul(hn::Sub(arr, hn::Set(d_f, minValue)),
                              hn::Set(d_f, constant / delta));
        auto recInt = hn::ConvertTo(d_i, hn::Add(recArr, hn::Set(d_f, 0.5f)));
        recArr = hn::ConvertTo(d_f, recInt);
        recArr = hn::MulAdd(recArr, hn::Set(d_f, delta / constant), hn::Set(d_f, minValue));
        auto diff = hn::Sub(arr, recArr);
        squaredSum = hn::MulAdd(diff, diff, squaredSum);
    }

    float result = hn::ReduceSum(d_f, squaredSum);

    // Tail: LoadN zero-pads; mask the diff so padding lanes don't contribute.
    const size_t remaining = length - i;
    if (remaining > 0) {
        const auto mask = hn::FirstN(d_f, remaining);
        auto arr    = hn::LoadN(d_f, vector + i, remaining);
        auto recArr = hn::Mul(hn::Sub(arr, hn::Set(d_f, minValue)),
                              hn::Set(d_f, constant / delta));
        auto recInt = hn::ConvertTo(d_i, hn::Add(recArr, hn::Set(d_f, 0.5f)));
        recArr = hn::ConvertTo(d_f, recInt);
        recArr = hn::MulAdd(recArr, hn::Set(d_f, delta / constant), hn::Set(d_f, minValue));
        auto diff = hn::IfThenElseZero(mask, hn::Sub(arr, recArr));
        result += hn::ReduceSum(d_f, hn::Mul(diff, diff));
    }

    return result;
}

// Keep the Java candidate order, float increments, baseline ratio, and strict
// greater-than tie rule. Reuse the same loss kernels, within one native dispatch.
HWY_FLATTEN float nvq_growth_rate(const float *vector, size_t length,
                                 float minValue, float maxValue, int nBits)
{
    const float baseline = nvq_uniform_loss(vector, length, minValue, maxValue, nBits);
    float coarse = 1e-2f;
    float best = 0x1p-149f;  // Java Float.MIN_VALUE (smallest positive subnormal).
    for (float gr = 1e-6f; gr < 20.0f; gr += 1.0f) {
        const float value = baseline / nvq_loss(vector, length, gr, 0.0f, minValue, maxValue, nBits);
        if (value > best) {
            best = value;
            coarse = gr;
        }
    }
    float fine = coarse;
    for (float gr = coarse - 1.0f; gr < coarse + 1.0f; gr += 0.1f) {
        const float value = baseline / nvq_loss(vector, length, gr, 0.0f, minValue, maxValue, nBits);
        if (value > best) {
            best = value;
            fine = gr;
        }
    }
    return fine;
}

// ─────────────────────────────────────────────────────────────────────────────
// Two dequantization helpers — used by the three NVQ 8-bit scoring kernels.
//
// dequantize_bytes  (tail / non-hot path)
//   Loads kLanes uint8 values via a narrow u8 tag, widens to int32 through
//   two PromoteTo calls, converts to float, then applies scale+bias+logitNQT.
//   Used only for the unaligned tail elements after the main FastLanes loop;
//   those elements' query floats are in their original (un-shuffled) order.
//
// dequantize_bytes_fastlanes  (hot path)
//   Accepts a Vec<Int32Tag> that is a full-width byte vector BitCast-ed to
//   kLanes int32 lanes (i.e., 4*kLanes bytes loaded in one 512-bit register).
//   Extracts the `part`-th byte from each int32 lane via shift-right + AND,
//   converts to float, and applies scale+bias+logitNQT.  All operations run
//   at the native SIMD width — no widening, no register-width changes.
//   Mirrors the Panama FastLanes strategy:
//   https://www.vldb.org/pvldb/vol16/p2132-afroozeh.pdf
// ─────────────────────────────────────────────────────────────────────────────
template <class FloatTag,
          class Int32Tag  = hn::RebindToSigned<FloatTag>,
          class Uint16Tag = hn::Rebind<uint16_t, Int32Tag>,
          class Uint8Tag  = hn::Rebind<uint8_t,  Int32Tag>>
HWY_INLINE hn::Vec<FloatTag>
dequantize_bytes(FloatTag d_f, Int32Tag d_i, Uint16Tag d_u16, Uint8Tag d_u8,
                 const uint8_t *HWY_RESTRICT quantized, size_t i,
                 float logisticScale, float logisticBias,
                 float invScaledAlpha, float scaledX0)
{
    const auto b_u8  = hn::LoadU(d_u8,  quantized + i);
    const auto b_u16 = hn::PromoteTo(d_u16, b_u8);
    const auto b_i32 = hn::PromoteTo(d_i,   b_u16);
    auto vb = hn::ConvertTo(d_f, b_i32);
    vb = hn::MulAdd(vb, hn::Set(d_f, logisticScale), hn::Set(d_f, logisticBias));
    return logitNQT(d_f, vb, invScaledAlpha, scaledX0);
}

template <class FloatTag,
          class Int32Tag = hn::RebindToSigned<FloatTag>>
HWY_INLINE hn::Vec<FloatTag>
dequantize_bytes_fastlanes(FloatTag d_f, Int32Tag d_i,
                           hn::Vec<Int32Tag> as_ints, int part,
                           float logisticScale, float logisticBias,
                           float invScaledAlpha, float scaledX0)
{
    // Extract the `part`-th byte from each int32 lane, then convert to float.
    // ShiftRightSame on a signed tag does arithmetic shift, but the AND with
    // 0xFF zeroes the sign-extended upper bits, giving an unsigned 0-255 value.
    auto shifted = hn::ShiftRightSame(as_ints, 8 * part);
    auto masked  = hn::And(shifted, hn::Set(d_i, 0xFF));
    auto vb      = hn::ConvertTo(d_f, masked);
    vb = hn::MulAdd(vb, hn::Set(d_f, logisticScale), hn::Set(d_f, logisticBias));
    return logitNQT(d_f, vb, invScaledAlpha, scaledX0);
}

HWY_FLATTEN float nvq_square_l2_distance_8bit(const float    *HWY_RESTRICT vector,
                                              const uint8_t  *HWY_RESTRICT quantized,
                                              size_t length,
                                              float alpha, float x0,
                                              float minValue, float maxValue)
{
    using FloatTag   = hn::ScalableTag<float>;
    using Int32Tag   = hn::RebindToSigned<FloatTag>;
    using Uint8x4Tag = hn::ScalableTag<uint8_t>;   // 4*kLanes lanes — same total width as FloatTag
    // Tail-path tags (narrower, used only outside the hot loop)
    using Uint16Tag  = hn::Rebind<uint16_t, Int32Tag>;
    using Uint8Tag   = hn::Rebind<uint8_t,  Int32Tag>;
    FloatTag   d_f;
    Int32Tag   d_i;
    Uint8x4Tag d_b;
    Uint16Tag  d_u16;
    Uint8Tag   d_u8;
    const size_t kLanes = hn::Lanes(d_f);

    float delta          = maxValue - minValue;
    float scaledAlpha    = alpha / delta;
    float invScaledAlpha = delta / alpha;
    float scaledX0       = x0 * delta;
    float logisticBias   = logisticNQT_scalar(minValue, scaledAlpha, scaledX0);
    float logisticScale  = (logisticNQT_scalar(maxValue, scaledAlpha, scaledX0) - logisticBias) / 255.0f;

    auto squaredSum = hn::Zero(d_f);

    // FastLanes main loop: load 4*kLanes bytes per iteration (full native width),
    // reinterpret as kLanes int32 values, and extract one byte per int32 via
    // shift+mask for each of the 4 parts.  Requires the query vector to have
    // been pre-shuffled by nvq_shuffle_query_in_place_8bit.
    size_t i = 0;
    for (; i + 4 * kLanes <= length; i += 4 * kLanes) {
        auto bytes   = hn::LoadU(d_b, quantized + i);
        auto as_ints = hn::BitCast(d_i, bytes);
        for (int part = 0; part < 4; ++part) {
            auto va   = hn::LoadU(d_f, vector + i + part * kLanes);
            auto vb   = dequantize_bytes_fastlanes(d_f, d_i, as_ints, part,
                                                   logisticScale, logisticBias,
                                                   invScaledAlpha, scaledX0);
            auto diff = hn::Sub(va, vb);
            squaredSum = hn::MulAdd(diff, diff, squaredSum);
        }
    }

    float result = hn::ReduceSum(d_f, squaredSum);

    // kLanes-aligned tail: query floats are un-shuffled here, so use the
    // sequential PromoteTo path which reads bytes in natural order.
    for (; i + kLanes <= length; i += kLanes) {
        auto va   = hn::LoadU(d_f, vector + i);
        auto vb   = dequantize_bytes(d_f, d_i, d_u16, d_u8, quantized, i,
                                     logisticScale, logisticBias, invScaledAlpha, scaledX0);
        auto diff = hn::Sub(va, vb);
        result += hn::ReduceSum(d_f, hn::Mul(diff, diff));
    }

    // Sub-kLanes tail: LoadN zero-pads; mask diff to exclude padding lanes.
    const size_t remaining = length - i;
    if (remaining > 0) {
        const auto mask  = hn::FirstN(d_f, remaining);
        auto va          = hn::LoadN(d_f,  vector    + i, remaining);
        const auto b_u8  = hn::LoadN(d_u8, quantized + i, remaining);
        const auto b_u16 = hn::PromoteTo(d_u16, b_u8);
        const auto b_i32 = hn::PromoteTo(d_i,   b_u16);
        auto vb          = hn::MulAdd(hn::ConvertTo(d_f, b_i32),
                                      hn::Set(d_f, logisticScale),
                                      hn::Set(d_f, logisticBias));
        vb = logitNQT(d_f, vb, invScaledAlpha, scaledX0);
        auto diff = hn::IfThenElseZero(mask, hn::Sub(va, vb));
        result += hn::ReduceSum(d_f, hn::Mul(diff, diff));
    }

    return result;
}

HWY_FLATTEN float nvq_dot_product_8bit(const float   *HWY_RESTRICT vector,
                                       const uint8_t *HWY_RESTRICT quantized,
                                       size_t length,
                                       float alpha, float x0,
                                       float minValue, float maxValue)
{
    using FloatTag   = hn::ScalableTag<float>;
    using Int32Tag   = hn::RebindToSigned<FloatTag>;
    using Uint8x4Tag = hn::ScalableTag<uint8_t>;   // 4*kLanes lanes — same total width as FloatTag
    using Uint16Tag  = hn::Rebind<uint16_t, Int32Tag>;
    using Uint8Tag   = hn::Rebind<uint8_t,  Int32Tag>;
    FloatTag   d_f;
    Int32Tag   d_i;
    Uint8x4Tag d_b;
    Uint16Tag  d_u16;
    Uint8Tag   d_u8;
    const size_t kLanes = hn::Lanes(d_f);

    float delta          = maxValue - minValue;
    float scaledAlpha    = alpha / delta;
    float invScaledAlpha = delta / alpha;
    float scaledX0       = x0 * delta;
    float logisticBias   = logisticNQT_scalar(minValue, scaledAlpha, scaledX0);
    float logisticScale  = (logisticNQT_scalar(maxValue, scaledAlpha, scaledX0) - logisticBias) / 255.0f;

    auto dotProd = hn::Zero(d_f);

    // FastLanes main loop: full-width byte load, shift+mask extraction.
    size_t i = 0;
    for (; i + 4 * kLanes <= length; i += 4 * kLanes) {
        auto bytes   = hn::LoadU(d_b, quantized + i);
        auto as_ints = hn::BitCast(d_i, bytes);
        for (int part = 0; part < 4; ++part) {
            auto va = hn::LoadU(d_f, vector + i + part * kLanes);
            auto vb = dequantize_bytes_fastlanes(d_f, d_i, as_ints, part,
                                                 logisticScale, logisticBias,
                                                 invScaledAlpha, scaledX0);
            dotProd = hn::MulAdd(va, vb, dotProd);
        }
    }

    float result = hn::ReduceSum(d_f, dotProd);

    // kLanes-aligned tail: un-shuffled query, sequential byte access.
    for (; i + kLanes <= length; i += kLanes) {
        auto va = hn::LoadU(d_f, vector + i);
        auto vb = dequantize_bytes(d_f, d_i, d_u16, d_u8, quantized, i,
                                   logisticScale, logisticBias, invScaledAlpha, scaledX0);
        result += hn::ReduceSum(d_f, hn::Mul(va, vb));
    }

    // Sub-kLanes tail: LoadN zero-pads va; 0 * vb = 0 for padding lanes.
    const size_t remaining = length - i;
    if (remaining > 0) {
        auto va          = hn::LoadN(d_f,  vector    + i, remaining);
        const auto b_u8  = hn::LoadN(d_u8, quantized + i, remaining);
        const auto b_u16 = hn::PromoteTo(d_u16, b_u8);
        const auto b_i32 = hn::PromoteTo(d_i,   b_u16);
        auto vb          = hn::MulAdd(hn::ConvertTo(d_f, b_i32),
                                      hn::Set(d_f, logisticScale),
                                      hn::Set(d_f, logisticBias));
        vb = logitNQT(d_f, vb, invScaledAlpha, scaledX0);
        result += hn::ReduceSum(d_f, hn::Mul(va, vb));
    }

    return result;
}

// nvq_shuffle_query_in_place_8bit
//
// Pre-processes the float query vector in-place so that nvq_cosine_8bit_packed,
// nvq_dot_product_8bit, and nvq_square_l2_distance_8bit can use the FastLanes
// byte-extraction strategy.  Only complete blocks of 4*kLanes floats are
// transposed; the remaining tail elements are left in their original order and
// processed by the sequential tail path inside each scoring kernel.
//
// The permutation applied is an in-place matrix transpose of 4×kLanes blocks:
// after the shuffle, shuffled[j*kLanes + k] == original[k*4 + j], so that
// when the scoring kernel extracts byte `j` from int32 slot `k` (via
// ShiftRight(8*j) & 0xFF), it lines up with query float at position j*kLanes+k.
HWY_FLATTEN void nvq_shuffle_query_in_place_8bit(float *HWY_RESTRICT vector,
                                                  size_t length)
{
    using FloatTag = hn::ScalableTag<float>;
    FloatTag d_f;
    const size_t kLanes = hn::Lanes(d_f);
    const size_t step   = 4 * kLanes;   // block size = number of bytes in a full-width vector
    for (size_t offset = 0; offset + step <= length; offset += step) {
        // Load all four interleaved streams before storing: the source aliases
        // the destination. The incomplete final block remains unshuffled.
        hn::Vec<FloatTag> a, b, c, d;
        hn::LoadInterleaved4(d_f, vector + offset, a, b, c, d);
        hn::StoreU(a, d_f, vector + offset);
        hn::StoreU(b, d_f, vector + offset + kLanes);
        hn::StoreU(c, d_f, vector + offset + 2 * kLanes);
        hn::StoreU(d, d_f, vector + offset + 3 * kLanes);
    }
}

// Returns sum and bMagnitude packed into a single int64_t:
//   bits [31:0]  = IEEE-754 bits of sum
//   bits [63:32] = IEEE-754 bits of bMagnitude
// The Java caller unpacks with Float.intBitsToFloat — no heap allocation needed.
HWY_FLATTEN int64_t nvq_cosine_8bit_packed(const float   *HWY_RESTRICT vector,
                                           const uint8_t *HWY_RESTRICT quantized,
                                           size_t length,
                                           float alpha, float x0,
                                           float minValue, float maxValue,
                                           const float   *HWY_RESTRICT centroid)
{
    using FloatTag   = hn::ScalableTag<float>;
    using Int32Tag   = hn::RebindToSigned<FloatTag>;
    using Uint8x4Tag = hn::ScalableTag<uint8_t>;   // 4*kLanes lanes — same total width as FloatTag
    using Uint16Tag  = hn::Rebind<uint16_t, Int32Tag>;
    using Uint8Tag   = hn::Rebind<uint8_t,  Int32Tag>;
    FloatTag   d_f;
    Int32Tag   d_i;
    Uint8x4Tag d_b;
    Uint16Tag  d_u16;
    Uint8Tag   d_u8;
    const size_t kLanes = hn::Lanes(d_f);

    float delta          = maxValue - minValue;
    float scaledAlpha    = alpha / delta;
    float invScaledAlpha = delta / alpha;
    float scaledX0       = x0 * delta;
    float logisticBias   = logisticNQT_scalar(minValue, scaledAlpha, scaledX0);
    float logisticScale  = (logisticNQT_scalar(maxValue, scaledAlpha, scaledX0) - logisticBias) / 255.0f;

    auto sumVec  = hn::Zero(d_f);
    auto bMagVec = hn::Zero(d_f);

    // FastLanes main loop: full-width byte load, shift+mask extraction.
    size_t i = 0;
    for (; i + 4 * kLanes <= length; i += 4 * kLanes) {
        auto bytes   = hn::LoadU(d_b, quantized + i);
        auto as_ints = hn::BitCast(d_i, bytes);
        for (int part = 0; part < 4; ++part) {
            auto va = hn::LoadU(d_f, vector   + i + part * kLanes);
            auto vc = hn::LoadU(d_f, centroid + i + part * kLanes);
            auto vb = dequantize_bytes_fastlanes(d_f, d_i, as_ints, part,
                                                 logisticScale, logisticBias,
                                                 invScaledAlpha, scaledX0);
            vb = hn::Add(vb, vc);
            sumVec  = hn::MulAdd(va, vb, sumVec);
            bMagVec = hn::MulAdd(vb, vb, bMagVec);
        }
    }

    float sum  = hn::ReduceSum(d_f, sumVec);
    float bMag = hn::ReduceSum(d_f, bMagVec);

    // kLanes-aligned tail: un-shuffled query and centroid, sequential bytes.
    for (; i + kLanes <= length; i += kLanes) {
        auto va = hn::LoadU(d_f, vector   + i);
        auto vc = hn::LoadU(d_f, centroid + i);
        auto vb = dequantize_bytes(d_f, d_i, d_u16, d_u8, quantized, i,
                                   logisticScale, logisticBias, invScaledAlpha, scaledX0);
        vb = hn::Add(vb, vc);
        sum  += hn::ReduceSum(d_f, hn::Mul(va, vb));
        bMag += hn::ReduceSum(d_f, hn::Mul(vb, vb));
    }

    // Sub-kLanes tail: LoadN zero-pads va and vc.  Mask vb before adding the
    // centroid so padding lanes contribute 0 to both sum and bMagnitude.
    const size_t remaining = length - i;
    if (remaining > 0) {
        const auto mask  = hn::FirstN(d_f, remaining);
        auto va          = hn::LoadN(d_f,  vector    + i, remaining);
        auto vc          = hn::LoadN(d_f,  centroid  + i, remaining);
        const auto b_u8  = hn::LoadN(d_u8, quantized + i, remaining);
        const auto b_u16 = hn::PromoteTo(d_u16, b_u8);
        const auto b_i32 = hn::PromoteTo(d_i,   b_u16);
        auto vb          = hn::MulAdd(hn::ConvertTo(d_f, b_i32),
                                      hn::Set(d_f, logisticScale),
                                      hn::Set(d_f, logisticBias));
        vb = logitNQT(d_f, vb, invScaledAlpha, scaledX0);
        auto vb_c = hn::Add(hn::IfThenElseZero(mask, vb), vc);
        sum  += hn::ReduceSum(d_f, hn::Mul(va, vb_c));
        bMag += hn::ReduceSum(d_f, hn::Mul(vb_c, vb_c));
    }

    int32_t sum_bits, bmag_bits;
    memcpy(&sum_bits,  &sum,  sizeof(float));
    memcpy(&bmag_bits, &bMag, sizeof(float));
    return ((int64_t)bmag_bits << 32) | (int64_t)(uint32_t)sum_bits;
}

// =============================================================================
// Int8 byte-vector similarity kernels
// =============================================================================
//
// These kernels operate on signed int8 (int8_t) vectors — e.g. the output of
// scalar quantization.  The generic path here (compiled for SSE4.2, AVX2, AVX3)
// widens i8→i16 using ReorderWidenMulAccumulate, then accumulates into i32.
//
// On the AVX3_DL (Ice Lake+) tier these implementations are overridden in
// jvector_avx3_dl_kernels.cpp with raw AVX-512 VNNI intrinsics — processing
// 64 bytes per VPDPBUSD clock in a single instruction.
// =============================================================================

// Horizontal dot product of two signed int8 vectors, as an exact int32.
HWY_INLINE int32_t DotProductI8(const int8_t *HWY_RESTRICT a, const int8_t *HWY_RESTRICT b, size_t length)
{
    const hn::ScalableTag<int8_t>                     d8;
    const hn::RepartitionToWideX2<decltype(d8)>       d32; // int32, lanes = len(d8)/4
    const hn::Repartition<int16_t, decltype(d32)>     d16; // int16
    const size_t lanes8 = hn::Lanes(d8);

#if JV_ARCH_AARCH64 && HWY_HAVE_SCALABLE
    // SVE multiplies four pairs of i8 into each i32 lane in one instruction (SDOT), without widening first.
    auto sum0 = hn::Zero(d32), sum1 = hn::Zero(d32), sum2 = hn::Zero(d32), sum3 = hn::Zero(d32);
    size_t at = 0;
    for (; at + 4 * lanes8 <= length; at += 4 * lanes8) {
        sum0 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(d8, a + at), hn::LoadU(d8, b + at), sum0);
        sum1 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(d8, a + at + lanes8), hn::LoadU(d8, b + at + lanes8), sum1);
        sum2 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(d8, a + at + 2 * lanes8), hn::LoadU(d8, b + at + 2 * lanes8), sum2);
        sum3 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(d8, a + at + 3 * lanes8), hn::LoadU(d8, b + at + 3 * lanes8), sum3);
    }
    for (; at + lanes8 <= length; at += lanes8) {
        sum0 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(d8, a + at), hn::LoadU(d8, b + at), sum0);
    }
    int32_t total = hn::ReduceSum(d32, hn::Add(hn::Add(sum0, sum1), hn::Add(sum2, sum3)));
    for (; at < length; at++) total += (int32_t)a[at] * (int32_t)b[at];
    return total;
#else
    // Four independent accumulators hide the multi-cycle MADD latency.
    auto acc0 = hn::Zero(d32), acc1 = hn::Zero(d32);
    auto acc2 = hn::Zero(d32), acc3 = hn::Zero(d32);
    auto acc0h = hn::Zero(d32), acc1h = hn::Zero(d32);
    auto acc2h = hn::Zero(d32), acc3h = hn::Zero(d32);
    size_t i = 0;
    for (; i + 4 * lanes8 <= length; i += 4 * lanes8) {
        auto va0 = hn::LoadU(d8, a + i);
        auto vb0 = hn::LoadU(d8, b + i);
        auto va1 = hn::LoadU(d8, a + i + lanes8);
        auto vb1 = hn::LoadU(d8, b + i + lanes8);
        auto va2 = hn::LoadU(d8, a + i + 2*lanes8);
        auto vb2 = hn::LoadU(d8, b + i + 2*lanes8);
        auto va3 = hn::LoadU(d8, a + i + 3*lanes8);
        auto vb3 = hn::LoadU(d8, b + i + 3*lanes8);

        // Promote to i16 and accumulate using ReorderWidenMulAccumulate (2 i16s -> 1 i32)
        acc0 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteLowerTo(d16, va0), hn::PromoteLowerTo(d16, vb0), acc0, acc0h);
        acc0 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteUpperTo(d16, va0), hn::PromoteUpperTo(d16, vb0), acc0, acc0h);
        acc1 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteLowerTo(d16, va1), hn::PromoteLowerTo(d16, vb1), acc1, acc1h);
        acc1 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteUpperTo(d16, va1), hn::PromoteUpperTo(d16, vb1), acc1, acc1h);
        acc2 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteLowerTo(d16, va2), hn::PromoteLowerTo(d16, vb2), acc2, acc2h);
        acc2 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteUpperTo(d16, va2), hn::PromoteUpperTo(d16, vb2), acc2, acc2h);
        acc3 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteLowerTo(d16, va3), hn::PromoteLowerTo(d16, vb3), acc3, acc3h);
        acc3 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteUpperTo(d16, va3), hn::PromoteUpperTo(d16, vb3), acc3, acc3h);
    }
    auto acc  = hn::Add(hn::Add(acc0,  acc1),  hn::Add(acc2,  acc3));
    auto acch = hn::Add(hn::Add(acc0h, acc1h), hn::Add(acc2h, acc3h));
    acc = hn::Add(acc, acch);

    for (; i + lanes8 <= length; i += lanes8) {
        auto va = hn::LoadU(d8, a + i);
        auto vb = hn::LoadU(d8, b + i);
        auto dummy_hi = hn::Zero(d32);
        acc = hn::ReorderWidenMulAccumulate(d32, hn::PromoteLowerTo(d16, va), hn::PromoteLowerTo(d16, vb), acc, dummy_hi);
        acc = hn::Add(acc, dummy_hi);
        dummy_hi = hn::Zero(d32);
        acc = hn::ReorderWidenMulAccumulate(d32, hn::PromoteUpperTo(d16, va), hn::PromoteUpperTo(d16, vb), acc, dummy_hi);
        acc = hn::Add(acc, dummy_hi);
    }
    int32_t result = hn::ReduceSum(d32, acc);
    for (; i < length; i++) result += (int32_t)a[i] * (int32_t)b[i];
    return result;
#endif
}

HWY_FLATTEN float dot_product_i8(const int8_t *HWY_RESTRICT a, size_t aoffset,
                                  const int8_t *HWY_RESTRICT b, size_t boffset,
                                  size_t length)
{
    return (float)DotProductI8(a + aoffset, b + boffset, length);
}

// The dot products of a query with four rows, which share the loads of the query.
HWY_INLINE void DotProducts1x4I8(const int8_t *HWY_RESTRICT q, const int8_t *HWY_RESTRICT r0, const int8_t *HWY_RESTRICT r1,
                                 const int8_t *HWY_RESTRICT r2, const int8_t *HWY_RESTRICT r3, size_t length,
                                 int32_t *HWY_RESTRICT out)
{
#if JV_ARCH_AARCH64 && HWY_HAVE_SCALABLE
    const hn::ScalableTag<int8_t>               d8;
    const hn::RepartitionToWideX2<decltype(d8)> d32;
    const size_t lanes8 = hn::Lanes(d8);
    auto sum0 = hn::Zero(d32), sum1 = hn::Zero(d32), sum2 = hn::Zero(d32), sum3 = hn::Zero(d32);
    size_t i = 0;
    for (; i + lanes8 <= length; i += lanes8) {
        const auto vq = hn::LoadU(d8, q + i);
        sum0 = hn::SumOfMulQuadAccumulate(d32, vq, hn::LoadU(d8, r0 + i), sum0);
        sum1 = hn::SumOfMulQuadAccumulate(d32, vq, hn::LoadU(d8, r1 + i), sum1);
        sum2 = hn::SumOfMulQuadAccumulate(d32, vq, hn::LoadU(d8, r2 + i), sum2);
        sum3 = hn::SumOfMulQuadAccumulate(d32, vq, hn::LoadU(d8, r3 + i), sum3);
    }
    int32_t t0 = hn::ReduceSum(d32, sum0), t1 = hn::ReduceSum(d32, sum1);
    int32_t t2 = hn::ReduceSum(d32, sum2), t3 = hn::ReduceSum(d32, sum3);
    for (; i < length; i++) {
        t0 += (int32_t)q[i] * r0[i];
        t1 += (int32_t)q[i] * r1[i];
        t2 += (int32_t)q[i] * r2[i];
        t3 += (int32_t)q[i] * r3[i];
    }
    out[0] = t0;
    out[1] = t1;
    out[2] = t2;
    out[3] = t3;
#else
    out[0] = DotProductI8(q, r0, length);
    out[1] = DotProductI8(q, r1, length);
    out[2] = DotProductI8(q, r2, length);
    out[3] = DotProductI8(q, r3, length);
#endif
}

// The exact int8 dot products of a query with `count` rows `stride` bytes apart, for scoring a gathered batch of
// int8-quantized vectors in one call.
HWY_FLATTEN void dot_rows_i8(const int8_t *HWY_RESTRICT q, size_t qoffset, const int8_t *HWY_RESTRICT rows,
                             size_t stride, size_t count, size_t length, int32_t *HWY_RESTRICT out)
{
    q += qoffset;
    size_t r = 0;
    for (; r + 4 <= count; r += 4) {
        const int8_t *row = rows + r * stride;
        DotProducts1x4I8(q, row, row + stride, row + 2 * stride, row + 3 * stride, length, out + r);
    }
    for (; r < count; ++r) {
        out[r] = DotProductI8(q, rows + r * stride, length);
    }
}

// The dot products of four queries with two rows.
HWY_INLINE void DotProducts4x2I8(const int8_t *HWY_RESTRICT q0, const int8_t *HWY_RESTRICT q1,
                                 const int8_t *HWY_RESTRICT q2, const int8_t *HWY_RESTRICT q3,
                                 const int8_t *HWY_RESTRICT r0, const int8_t *HWY_RESTRICT r1,
                                 size_t length, int32_t *HWY_RESTRICT d0, int32_t *HWY_RESTRICT d1,
                                 int32_t *HWY_RESTRICT d2, int32_t *HWY_RESTRICT d3)
{
#if JV_ARCH_AARCH64 && HWY_HAVE_SCALABLE
    const hn::ScalableTag<int8_t>               d8;
    const hn::RepartitionToWideX2<decltype(d8)> d32;
    const size_t lanes8 = hn::Lanes(d8);
    auto s00 = hn::Zero(d32), s01 = hn::Zero(d32), s10 = hn::Zero(d32), s11 = hn::Zero(d32);
    auto s20 = hn::Zero(d32), s21 = hn::Zero(d32), s30 = hn::Zero(d32), s31 = hn::Zero(d32);
    size_t i = 0;
    for (; i + lanes8 <= length; i += lanes8) {
        const auto v0 = hn::LoadU(d8, r0 + i), v1 = hn::LoadU(d8, r1 + i);
        const auto a0 = hn::LoadU(d8, q0 + i), a1 = hn::LoadU(d8, q1 + i);
        const auto a2 = hn::LoadU(d8, q2 + i), a3 = hn::LoadU(d8, q3 + i);
        s00 = hn::SumOfMulQuadAccumulate(d32, a0, v0, s00);
        s01 = hn::SumOfMulQuadAccumulate(d32, a0, v1, s01);
        s10 = hn::SumOfMulQuadAccumulate(d32, a1, v0, s10);
        s11 = hn::SumOfMulQuadAccumulate(d32, a1, v1, s11);
        s20 = hn::SumOfMulQuadAccumulate(d32, a2, v0, s20);
        s21 = hn::SumOfMulQuadAccumulate(d32, a2, v1, s21);
        s30 = hn::SumOfMulQuadAccumulate(d32, a3, v0, s30);
        s31 = hn::SumOfMulQuadAccumulate(d32, a3, v1, s31);
    }
    d0[0] = hn::ReduceSum(d32, s00); d0[1] = hn::ReduceSum(d32, s01);
    d1[0] = hn::ReduceSum(d32, s10); d1[1] = hn::ReduceSum(d32, s11);
    d2[0] = hn::ReduceSum(d32, s20); d2[1] = hn::ReduceSum(d32, s21);
    d3[0] = hn::ReduceSum(d32, s30); d3[1] = hn::ReduceSum(d32, s31);
    for (; i < length; i++) {
        d0[0] += (int32_t)q0[i] * r0[i]; d0[1] += (int32_t)q0[i] * r1[i];
        d1[0] += (int32_t)q1[i] * r0[i]; d1[1] += (int32_t)q1[i] * r1[i];
        d2[0] += (int32_t)q2[i] * r0[i]; d2[1] += (int32_t)q2[i] * r1[i];
        d3[0] += (int32_t)q3[i] * r0[i]; d3[1] += (int32_t)q3[i] * r1[i];
    }
#else
    d0[0] = DotProductI8(q0, r0, length); d0[1] = DotProductI8(q0, r1, length);
    d1[0] = DotProductI8(q1, r0, length); d1[1] = DotProductI8(q1, r1, length);
    d2[0] = DotProductI8(q2, r0, length); d2[1] = DotProductI8(q2, r1, length);
    d3[0] = DotProductI8(q3, r0, length); d3[1] = DotProductI8(q3, r1, length);
#endif
}

#if JV_SVE_I8MM
// The int8 matrix-multiply instruction (SMMLA) gives the four dot products of two vectors with two others, 8 bytes of
// each per 128 bits, so it does twice the multiplications of SDOT. It wants the two vectors of a pair interleaved, 8
// bytes at a time. The SVE tiers are compiled without the extension: these functions enable it, and are only called
// after the check below.
#define JV_I8MM __attribute__((target("+i8mm")))

static bool HaveSveI8mm()
{
    static const bool have = (getauxval(AT_HWCAP2) & (1UL << 9)) != 0; // HWCAP2_SVEI8MM
    return have;
}

// Interleaves a and b into 2 * (length rounded up to a vector) bytes, the last vectors padded with zeros.
JV_I8MM static void PackPairI8(const int8_t *a, const int8_t *b, size_t length, int8_t *HWY_RESTRICT out)
{
    const size_t vl = svcntb();
    const svbool_t all = svptrue_b8();
    for (size_t i = 0; i < length; i += vl, out += 2 * vl) {
        const svbool_t some = svwhilelt_b8_u64(i, length);
        const svint64_t va = svreinterpret_s64_s8(svld1_s8(some, a + i));
        const svint64_t vb = svreinterpret_s64_s8(svld1_s8(some, b + i));
        svst1_s8(all, out, svreinterpret_s8_s64(svzip1_s64(va, vb)));
        svst1_s8(all, out + vl, svreinterpret_s8_s64(svzip2_s64(va, vb)));
    }
}

// Adds up the 128-bit parts, each (a.r0, a.r1, b.r0, b.r1), and stores a's two dot products and b's.
JV_I8MM static inline void StoreDotPair(svint32_t sum, int32_t *a, int32_t *b)
{
    int32_t parts[64]; // the longest SVE vector
    svst1_s32(svptrue_b32(), parts, sum);
    int32x4_t total = vld1q_s32(parts);
    for (size_t k = 4; k < svcntw(); k += 4) total = vaddq_s32(total, vld1q_s32(parts + k));
    vst1_s32(a, vget_low_s32(total));
    vst1_s32(b, vget_high_s32(total));
}

// The dot products of two packed pairs of queries with `pairs` packed pairs of rows, each `bytes` long: dots[g][r].
JV_I8MM __attribute__((noinline)) static void DotPairsI8(const int8_t *q01, const int8_t *q23, const int8_t *rows,
                                                         size_t pairs, size_t bytes, int32_t *const dots[4])
{
    const size_t vl = svcntb();
    const svbool_t all = svptrue_b8();
    size_t p = 0;
    for (; p + 4 <= pairs; p += 4) {
        const int8_t *r0 = rows + p * bytes, *r1 = r0 + bytes, *r2 = r1 + bytes, *r3 = r2 + bytes;
        svint32_t a0 = svdup_n_s32(0), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        for (size_t i = 0; i < bytes; i += vl) {
            const svint8_t qa = svld1_s8(all, q01 + i), qb = svld1_s8(all, q23 + i);
            const svint8_t v0 = svld1_s8(all, r0 + i), v1 = svld1_s8(all, r1 + i);
            const svint8_t v2 = svld1_s8(all, r2 + i), v3 = svld1_s8(all, r3 + i);
            a0 = svmmla_s32(a0, qa, v0);
            a1 = svmmla_s32(a1, qa, v1);
            a2 = svmmla_s32(a2, qa, v2);
            a3 = svmmla_s32(a3, qa, v3);
            b0 = svmmla_s32(b0, qb, v0);
            b1 = svmmla_s32(b1, qb, v1);
            b2 = svmmla_s32(b2, qb, v2);
            b3 = svmmla_s32(b3, qb, v3);
        }
        StoreDotPair(a0, dots[0] + 2 * p, dots[1] + 2 * p);
        StoreDotPair(a1, dots[0] + 2 * p + 2, dots[1] + 2 * p + 2);
        StoreDotPair(a2, dots[0] + 2 * p + 4, dots[1] + 2 * p + 4);
        StoreDotPair(a3, dots[0] + 2 * p + 6, dots[1] + 2 * p + 6);
        StoreDotPair(b0, dots[2] + 2 * p, dots[3] + 2 * p);
        StoreDotPair(b1, dots[2] + 2 * p + 2, dots[3] + 2 * p + 2);
        StoreDotPair(b2, dots[2] + 2 * p + 4, dots[3] + 2 * p + 4);
        StoreDotPair(b3, dots[2] + 2 * p + 6, dots[3] + 2 * p + 6);
    }
    for (; p < pairs; p++) {
        const int8_t *r0 = rows + p * bytes;
        svint32_t a0 = svdup_n_s32(0), b0 = a0;
        for (size_t i = 0; i < bytes; i += vl) {
            const svint8_t v0 = svld1_s8(all, r0 + i);
            a0 = svmmla_s32(a0, svld1_s8(all, q01 + i), v0);
            b0 = svmmla_s32(b0, svld1_s8(all, q23 + i), v0);
        }
        StoreDotPair(a0, dots[0] + 2 * p, dots[1] + 2 * p);
        StoreDotPair(b0, dots[2] + 2 * p, dots[3] + 2 * p);
    }
}
#endif // JV_SVE_I8MM

// Compares several AINT8 vectors with a block of others and reports only those nearer than each one's bar.
//
// `vectors` and `rows`, which may be the same array, hold vectors `vector_stride` and `stride` bytes apart, each
// `dimension` codes followed by four floats: scale t, offset o, t times the code sum w, and squared length l
// (AffineInt8Quantization's rows for EUCLIDEAN). The squared distance of a and b is
// l_a + l_b - 2 (D o_a o_b + o_a w_b + o_b w_a + t_a t_b (q_a . q_b)). The vectors queries[0, query_count) are compared
// with rows [first, first + count), count <= 64. Query i's hits, those with a distance below bars[i], are left in row
// order at hit_rows[i * count] and hit_distances[i * count], and their number in hit_counts[i].
HWY_FLATTEN void nearest_aint8(const int8_t *HWY_RESTRICT vectors, size_t vector_stride,
                               const int32_t *HWY_RESTRICT queries, size_t query_count,
                               const int8_t *HWY_RESTRICT rows, size_t stride, size_t dimension,
                               size_t first, size_t count, const float *HWY_RESTRICT bars,
                               int32_t *HWY_RESTRICT hit_counts, int32_t *HWY_RESTRICT hit_rows,
                               float *HWY_RESTRICT hit_distances)
{
    constexpr size_t kMaxRows = 64;
    const int8_t *block = rows + first * stride;
    // The block's terms, one kind at a time
    float t[kMaxRows], o[kMaxRows], w[kMaxRows], l[kMaxRows];
    for (size_t r = 0; r < count; r++) {
        float terms[4];
        memcpy(terms, block + r * stride + dimension, sizeof(terms));
        t[r] = terms[0]; o[r] = terms[1]; w[r] = terms[2]; l[r] = terms[3];
    }
    const hn::ScalableTag<float>                df;
    const hn::RebindToSigned<decltype(df)>      di;
    const size_t lanes = hn::Lanes(df);
    const auto two = hn::Set(df, 2.0f);
    int32_t dots[4][kMaxRows + 1]; // an odd last row is paired with itself

#if JV_SVE_I8MM
    // The block is packed once for all queries, if they are enough to pay for that. 64 rows fit up to 2048 dimensions.
    constexpr size_t kPackedBytes = 128 << 10, kMinQueries = 8;
    const size_t vl = svcntb(), padded = (dimension + vl - 1) / vl * vl, pairs = (count + 1) / 2;
    const bool packed = query_count >= kMinQueries && 2 * pairs * padded <= kPackedBytes
                        && 2 * padded <= kPackedBytes / 4 && HaveSveI8mm();
    alignas(64) int8_t packed_rows[kPackedBytes];
    alignas(64) int8_t packed_queries[2][kPackedBytes / 4];
    if (packed) {
        for (size_t p = 0; p < pairs; p++) {
            const int8_t *a = block + 2 * p * stride;
            PackPairI8(a, 2 * p + 1 < count ? a + stride : a, dimension, packed_rows + 2 * p * padded);
        }
    }
#endif
    for (size_t i = 0; i < query_count; i += 4) {
        const size_t group = HWY_MIN(size_t{4}, query_count - i);
        const int8_t *q[4];
        for (size_t g = 0; g < 4; g++) q[g] = vectors + (size_t)queries[i + (g < group ? g : 0)] * vector_stride;
        size_t r = 0;
#if JV_SVE_I8MM
        if (packed) {
            PackPairI8(q[0], q[1], dimension, packed_queries[0]);
            PackPairI8(q[2], q[3], dimension, packed_queries[1]);
            int32_t *const out[4] = {dots[0], dots[1], dots[2], dots[3]};
            DotPairsI8(packed_queries[0], packed_queries[1], packed_rows, pairs, 2 * padded, out);
            r = count;
        }
#endif
        if (group == 4) {
            for (; r + 2 <= count; r += 2) {
                DotProducts4x2I8(q[0], q[1], q[2], q[3], block + r * stride, block + (r + 1) * stride, dimension,
                                 dots[0] + r, dots[1] + r, dots[2] + r, dots[3] + r);
            }
        }
        for (size_t g = 0; g < group; g++) {
            for (size_t s = r; s < count; s++) dots[g][s] = DotProductI8(q[g], block + s * stride, dimension);
        }
        for (size_t g = 0; g < group; g++) {
            float terms[4];
            memcpy(terms, q[g] + dimension, sizeof(terms));
            const float qt = terms[0], qo = terms[1], ql = terms[3], bar = bars[i + g];
            const float base = (float)dimension * qo + terms[2];
            int32_t *hr = hit_rows + (i + g) * count;
            float *hd = hit_distances + (i + g) * count;
            size_t hits = 0, s = 0;
            const auto vqt = hn::Set(df, qt), vqo = hn::Set(df, qo), vql = hn::Set(df, ql);
            const auto vbase = hn::Set(df, base), vbar = hn::Set(df, bar);
            for (; s + lanes <= count; s += lanes) {
                const auto dot = hn::ConvertTo(df, hn::LoadU(di, dots[g] + s));
                const auto product = hn::Add(hn::Add(hn::Mul(hn::LoadU(df, o + s), vbase), hn::Mul(vqo, hn::LoadU(df, w + s))),
                                             hn::Mul(hn::Mul(vqt, hn::LoadU(df, t + s)), dot));
                const auto d = hn::Max(hn::Zero(df), hn::Sub(hn::Add(vql, hn::LoadU(df, l + s)), hn::Mul(two, product)));
                const auto near = hn::Lt(d, vbar);
                if (hn::AllFalse(df, near)) continue; // the usual case once the bar is low
                // A whole vector may be written, but hits <= s, so it ends within this query's part of the output.
                hn::CompressStore(hn::Iota(di, (int32_t)(first + s)), hn::RebindMask(di, near), di, hr + hits);
                hits += hn::CompressStore(d, near, df, hd + hits);
            }
            for (; s < count; s++) {
                const float product = o[s] * base + qo * w[s] + qt * t[s] * (float)dots[g][s];
                float d = ql + l[s] - 2.0f * product;
                if (!(d > 0.0f)) d = 0.0f;
                if (d < bar) {
                    hr[hits] = (int32_t)(first + s);
                    hd[hits++] = d;
                }
            }
            hit_counts[i + g] = (int32_t)hits;
        }
    }
}

// The squared distances of one AINT8 vector, stored as for nearest_aint8, to `count` others scattered over up to four
// arrays. where[i] is the i-th one's offset in its array, times four, plus the number of the array.
//
// `next` tells the same of vectors that a later call will need: they are fetched into the L2 cache meanwhile, a few after
// each comparison, so that the processor does not have to wait for them then.
HWY_FLATTEN void distances_aint8(const int8_t *query, size_t query_offset, const int8_t *array0, const int8_t *array1,
                                 const int8_t *array2, const int8_t *array3, const int64_t *HWY_RESTRICT where, size_t count,
                                 size_t dimension, const int64_t *HWY_RESTRICT next, size_t next_count,
                                 float *HWY_RESTRICT distances)
{
    const int8_t *const arrays[4] = {array0, array1, array2, array3};
    const int8_t *q = query + query_offset;
    float own[4];
    memcpy(own, q + dimension, sizeof(own));
    const float base = (float)dimension * own[1] + own[2];
    const size_t bytes = dimension + sizeof(own);
    size_t fetched = 0;
    for (size_t r = 0; r < count; r += 4) {
        const size_t group = HWY_MIN(size_t{4}, count - r);
        const int8_t *row[4];
        int32_t dots[4];
        for (size_t g = 0; g < group; g++) row[g] = arrays[where[r + g] & 3] + (where[r + g] >> 2);
        if (group == 4) DotProducts1x4I8(q, row[0], row[1], row[2], row[3], dimension, dots);
        else for (size_t g = 0; g < group; g++) dots[g] = DotProductI8(q, row[g], dimension);
        for (size_t g = 0; g < group; g++) {
            float terms[4];
            memcpy(terms, row[g] + dimension, sizeof(terms));
            const float product = terms[1] * base + own[1] * terms[2] + own[0] * terms[0] * (float)dots[g];
            const float d = own[3] + terms[3] - 2.0f * product;
            distances[r + g] = d > 0.0f ? d : 0.0f;
        }
        for (const size_t due = next_count * (r + group) / count; fetched < due; fetched++) {
            const int8_t *v = arrays[next[fetched] & 3] + (next[fetched] >> 2);
            for (size_t at = 0; at < bytes; at += 64) __builtin_prefetch(v + at, 0, 2);
            __builtin_prefetch(v + bytes - 1, 0, 2);
        }
    }
}

// Sum of squared differences of two signed int8 vectors.
// Promote i8→i16, subtract in i16, then ReorderWidenMulAccumulate into i32.
HWY_FLATTEN float euclidean_i8(const int8_t *HWY_RESTRICT a, size_t aoffset,
                                const int8_t *HWY_RESTRICT b, size_t boffset,
                                size_t length)
{
    a += aoffset;
    b += boffset;
    const hn::ScalableTag<int8_t>                     d8;
    const hn::RepartitionToWideX2<decltype(d8)>       d32; // int32, lanes = len(d8)/4
    const size_t lanes8 = hn::Lanes(d8);

    auto acc0 = hn::Zero(d32), acc0h = hn::Zero(d32);
    auto acc1 = hn::Zero(d32), acc1h = hn::Zero(d32);
    auto acc2 = hn::Zero(d32), acc2h = hn::Zero(d32);
    auto acc3 = hn::Zero(d32), acc3h = hn::Zero(d32);
    size_t i = 0;
    for (; i + 4 * lanes8 <= length; i += 4 * lanes8) {
#define DO_EUCL_BLOCK(off, lo_var, hi_var)                                                   \
        {                                                                                    \
            const hn::RepartitionToWide<decltype(d8)> _d16;                                 \
            auto _va8     = hn::LoadU(d8, a + i + (off));                                   \
            auto _vb8     = hn::LoadU(d8, b + i + (off));                                   \
            auto _diff_lo = hn::Sub(hn::PromoteLowerTo(_d16, _va8),                         \
                                    hn::PromoteLowerTo(_d16, _vb8));                         \
            auto _diff_hi = hn::Sub(hn::PromoteUpperTo(_d16, _va8),                         \
                                    hn::PromoteUpperTo(_d16, _vb8));                         \
            lo_var = hn::ReorderWidenMulAccumulate(d32, _diff_lo, _diff_lo, lo_var, hi_var); \
            lo_var = hn::ReorderWidenMulAccumulate(d32, _diff_hi, _diff_hi, lo_var, hi_var); \
        }
        DO_EUCL_BLOCK(0,          acc0, acc0h)
        DO_EUCL_BLOCK(lanes8,     acc1, acc1h)
        DO_EUCL_BLOCK(2*lanes8,   acc2, acc2h)
        DO_EUCL_BLOCK(3*lanes8,   acc3, acc3h)
#undef DO_EUCL_BLOCK
    }
    auto acc  = hn::Add(hn::Add(acc0,  acc1),  hn::Add(acc2,  acc3));
    auto acch = hn::Add(hn::Add(acc0h, acc1h), hn::Add(acc2h, acc3h));
    acc = hn::Add(acc, acch);
    for (; i + lanes8 <= length; i += lanes8) {
        const hn::RepartitionToWide<decltype(d8)> d16;
        auto va8     = hn::LoadU(d8, a + i);
        auto vb8     = hn::LoadU(d8, b + i);
        auto diff_lo = hn::Sub(hn::PromoteLowerTo(d16, va8), hn::PromoteLowerTo(d16, vb8));
        auto diff_hi = hn::Sub(hn::PromoteUpperTo(d16, va8), hn::PromoteUpperTo(d16, vb8));
        auto dummy_hi = hn::Zero(d32);
        acc = hn::ReorderWidenMulAccumulate(d32, diff_lo, diff_lo, acc, dummy_hi);
        acc = hn::Add(acc, dummy_hi);
        dummy_hi = hn::Zero(d32);
        acc = hn::ReorderWidenMulAccumulate(d32, diff_hi, diff_hi, acc, dummy_hi);
        acc = hn::Add(acc, dummy_hi);
    }
    int32_t result = hn::ReduceSum(d32, acc);
    for (; i < length; i++) {
        int32_t d = (int32_t)a[i] - (int32_t)b[i];
        result += d * d;
    }
    return (float)result;
}

// Cosine similarity of two signed int8 vectors.
// Computes dot(a,b), dot(a,a), dot(b,b) in parallel over a single pass.
HWY_FLATTEN float cosine_i8(const int8_t *HWY_RESTRICT a, size_t aoffset,
                             const int8_t *HWY_RESTRICT b, size_t boffset,
                             size_t length)
{
    a += aoffset;
    b += boffset;
    const hn::ScalableTag<int8_t>                     d8;
    const hn::RepartitionToWideX2<decltype(d8)>       d32;
    const hn::Repartition<int16_t, decltype(d32)>     d16;
    const size_t lanes8 = hn::Lanes(d8);

    auto dot       = hn::Zero(d32);
    auto doth      = hn::Zero(d32);
    auto normA     = hn::Zero(d32);
    auto normAh    = hn::Zero(d32);
    auto normB     = hn::Zero(d32);
    auto normBh    = hn::Zero(d32);

    size_t i = 0;
    for (; i + lanes8 <= length; i += lanes8) {
        auto va = hn::LoadU(d8, a + i);
        auto vb = hn::LoadU(d8, b + i);
        auto va_lo = hn::PromoteLowerTo(d16, va);
        auto va_hi = hn::PromoteUpperTo(d16, va);
        auto vb_lo = hn::PromoteLowerTo(d16, vb);
        auto vb_hi = hn::PromoteUpperTo(d16, vb);

        dot   = hn::ReorderWidenMulAccumulate(d32, va_lo, vb_lo, dot, doth);
        dot   = hn::ReorderWidenMulAccumulate(d32, va_hi, vb_hi, dot, doth);
        normA = hn::ReorderWidenMulAccumulate(d32, va_lo, va_lo, normA, normAh);
        normA = hn::ReorderWidenMulAccumulate(d32, va_hi, va_hi, normA, normAh);
        normB = hn::ReorderWidenMulAccumulate(d32, vb_lo, vb_lo, normB, normBh);
        normB = hn::ReorderWidenMulAccumulate(d32, vb_hi, vb_hi, normB, normBh);
    }

    dot   = hn::Add(dot, doth);
    normA = hn::Add(normA, normAh);
    normB = hn::Add(normB, normBh);

    int64_t dotResult   = (int64_t)hn::ReduceSum(d32, dot);
    int64_t normAResult = (int64_t)hn::ReduceSum(d32, normA);
    int64_t normBResult = (int64_t)hn::ReduceSum(d32, normB);

    for (; i < length; i++) {
        int32_t ai = a[i], bi = b[i];
        dotResult   += ai * bi;
        normAResult += ai * ai;
        normBResult += bi * bi;
    }
    return (float)(dotResult / sqrt((double)normAResult * (double)normBResult));
}

// Query table for one PQ subspace from its transposed codebook: transposed[t * clusterCount + c] is dimension t of
// centroid c, so each vector holds one dimension of consecutive centroids and every centroid's score builds up lane
// by lane with multiply-adds against the broadcast query value, with no horizontal reductions. Four vectors of
// centroids are in flight; the last centroids use a partial vector. The query is centered here, query[t] - center[t].
// Writes clusterCount floats to out.
template <DistanceType DT>
HWY_INLINE void calculate_partial_sums_transposed(const float *HWY_RESTRICT transposed,
                                                  size_t size,
                                                  int clusterCount,
                                                  const float *HWY_RESTRICT query,
                                                  const float *HWY_RESTRICT center,
                                                  float *HWY_RESTRICT out)
{
    const hn::ScalableTag<float> df;
    const size_t N = hn::Lanes(df);
    const size_t k = static_cast<size_t>(clusterCount);
    size_t c = 0;
    for (; c + 4 * N <= k; c += 4 * N) {
        auto a0 = hn::Zero(df), a1 = hn::Zero(df), a2 = hn::Zero(df), a3 = hn::Zero(df);
        const float *row = transposed + c;
        for (size_t t = 0; t < size; ++t, row += k) {
            const auto x = hn::Set(df, query[t] - center[t]);
            if constexpr (DT == DistanceType::DotProduct) {
                a0 = hn::MulAdd(hn::LoadU(df, row), x, a0);
                a1 = hn::MulAdd(hn::LoadU(df, row + N), x, a1);
                a2 = hn::MulAdd(hn::LoadU(df, row + 2 * N), x, a2);
                a3 = hn::MulAdd(hn::LoadU(df, row + 3 * N), x, a3);
            } else {
                const auto d0 = hn::Sub(hn::LoadU(df, row), x);
                const auto d1 = hn::Sub(hn::LoadU(df, row + N), x);
                const auto d2 = hn::Sub(hn::LoadU(df, row + 2 * N), x);
                const auto d3 = hn::Sub(hn::LoadU(df, row + 3 * N), x);
                a0 = hn::MulAdd(d0, d0, a0);
                a1 = hn::MulAdd(d1, d1, a1);
                a2 = hn::MulAdd(d2, d2, a2);
                a3 = hn::MulAdd(d3, d3, a3);
            }
        }
        hn::StoreU(a0, df, out + c);
        hn::StoreU(a1, df, out + c + N);
        hn::StoreU(a2, df, out + c + 2 * N);
        hn::StoreU(a3, df, out + c + 3 * N);
    }
    for (; c < k; c += N) {
        const size_t n = std::min(N, k - c);
        auto a = hn::Zero(df);
        const float *row = transposed + c;
        for (size_t t = 0; t < size; ++t, row += k) {
            const auto x = hn::Set(df, query[t] - center[t]);
            if constexpr (DT == DistanceType::DotProduct) {
                a = hn::MulAdd(hn::LoadN(df, row, n), x, a);
            } else {
                const auto diff = hn::Sub(hn::LoadN(df, row, n), x);
                a = hn::MulAdd(diff, diff, a);
            }
        }
        hn::StoreN(a, df, out + c, n);
    }
}

HWY_FLATTEN void calculate_partial_sums_transposed_f32(const float *transposed,
                                                       const int *subspaceSizes,
                                                       const int *subspaceOffsets,
                                                       int subspaceCount,
                                                       int clusterCount,
                                                       const float *query,
                                                       const float *center,
                                                       int dot,
                                                       float *partialSums)
{
    // The whole table in one call: subspace m starts at clusterCount * subspaceOffsets[m] in transposed.
    for (int m = 0; m < subspaceCount; ++m) {
        const size_t size = static_cast<size_t>(subspaceSizes[m]);
        const size_t offset = static_cast<size_t>(subspaceOffsets[m]);
        const float *t = transposed + static_cast<size_t>(clusterCount) * offset;
        float *out = partialSums + static_cast<size_t>(m) * static_cast<size_t>(clusterCount);
        if (dot)
            calculate_partial_sums_transposed<DistanceType::DotProduct>(t, size, clusterCount, query + offset, center + offset, out);
        else
            calculate_partial_sums_transposed<DistanceType::Euclidean>(t, size, clusterCount, query + offset, center + offset, out);
    }
}

// The nearest centroid of each PQ subspace from transposed codebooks, with the squared distances of
// calculate_partial_sums_transposed kept in registers instead of a table: four vectors of centroids are in flight,
// and each lane keeps its smallest distance and that centroid's index (a float, exact up to 2^24), updated only on a
// strictly smaller distance so it holds the lane's first nearest centroid. The subspace's nearest is the smallest
// index among the lanes holding the minimum, so equal distances keep the first centroid. Writes one code per
// subspace and returns the sum of the chosen squared distances (not finite when the point is not).
template <size_t kLanes>
HWY_INLINE float closest_centroids_transposed_lanes(const float *transposed,
                                                    const int *subspaceSizes,
                                                    const int *subspaceOffsets,
                                                    int subspaceCount,
                                                    int clusterCount,
                                                    const float *point,
                                                    const float *center,
                                                    unsigned char *codes)
{
    // 128 or 256 bits, never 512: an encode runs between other work on the same core, as in a graph insert, and
    // dense 512-bit multiply-adds there lower the core's clock for the code that follows.
    const hn::CappedTag<float, kLanes> df;
    const size_t N = hn::Lanes(df);
    const size_t k = static_cast<size_t>(clusterCount);
    const auto step = hn::Set(df, static_cast<float>(N));
    float total = 0;
    for (int m = 0; m < subspaceCount; ++m) {
        const size_t size = static_cast<size_t>(subspaceSizes[m]);
        const size_t offset = static_cast<size_t>(subspaceOffsets[m]);
        const float *t = transposed + k * offset;
        const float *q = point + offset;
        const float *mu = center + offset;
        auto best = hn::Set(df, HUGE_VALF);
        auto bestIndex = hn::Zero(df);
        auto index = hn::Iota(df, 0.0f);
        size_t c = 0;
        for (; c + 4 * N <= k; c += 4 * N) {
            auto a0 = hn::Zero(df), a1 = hn::Zero(df), a2 = hn::Zero(df), a3 = hn::Zero(df);
            const float *row = t + c;
            for (size_t d = 0; d < size; ++d, row += k) {
                const auto x = hn::Set(df, q[d] - mu[d]);
                const auto d0 = hn::Sub(hn::LoadU(df, row), x);
                const auto d1 = hn::Sub(hn::LoadU(df, row + N), x);
                const auto d2 = hn::Sub(hn::LoadU(df, row + 2 * N), x);
                const auto d3 = hn::Sub(hn::LoadU(df, row + 3 * N), x);
                a0 = hn::MulAdd(d0, d0, a0);
                a1 = hn::MulAdd(d1, d1, a1);
                a2 = hn::MulAdd(d2, d2, a2);
                a3 = hn::MulAdd(d3, d3, a3);
            }
            auto lt = hn::Lt(a0, best);
            best = hn::IfThenElse(lt, a0, best);
            bestIndex = hn::IfThenElse(lt, index, bestIndex);
            index = hn::Add(index, step);
            lt = hn::Lt(a1, best);
            best = hn::IfThenElse(lt, a1, best);
            bestIndex = hn::IfThenElse(lt, index, bestIndex);
            index = hn::Add(index, step);
            lt = hn::Lt(a2, best);
            best = hn::IfThenElse(lt, a2, best);
            bestIndex = hn::IfThenElse(lt, index, bestIndex);
            index = hn::Add(index, step);
            lt = hn::Lt(a3, best);
            best = hn::IfThenElse(lt, a3, best);
            bestIndex = hn::IfThenElse(lt, index, bestIndex);
            index = hn::Add(index, step);
        }
        for (; c < k; c += N) {
            const size_t n = std::min(N, k - c);
            auto a = hn::Zero(df);
            const float *row = t + c;
            for (size_t d = 0; d < size; ++d, row += k) {
                const auto diff = hn::Sub(hn::LoadN(df, row, n), hn::Set(df, q[d] - mu[d]));
                a = hn::MulAdd(diff, diff, a);
            }
            const auto lt = hn::And(hn::Lt(a, best), hn::FirstN(df, n));
            best = hn::IfThenElse(lt, a, best);
            bestIndex = hn::IfThenElse(lt, index, bestIndex);
            index = hn::Add(index, step);
        }
        const float min = hn::ReduceMin(df, best);
        const auto ties = hn::Eq(best, hn::Set(df, min));
        const float nearest = hn::ReduceMin(df, hn::IfThenElse(ties, bestIndex, hn::Set(df, HUGE_VALF)));
        codes[m] = static_cast<unsigned char>(static_cast<int>(nearest));
        total += min;
    }
    return total;
}

// The width Panama uses: 256 bits when the widest subspace has 8 to 15 dimensions, else 128. Each lane sums one
// centroid's distance in dimension order at either width, so the codes and the sum do not depend on it.
HWY_FLATTEN float closest_centroids_transposed_f32(const float *transposed,
                                                   const int *subspaceSizes,
                                                   const int *subspaceOffsets,
                                                   int subspaceCount,
                                                   int clusterCount,
                                                   const float *point,
                                                   const float *center,
                                                   unsigned char *codes)
{
    int widest = 0;
    for (int m = 0; m < subspaceCount; ++m) widest = std::max(widest, subspaceSizes[m]);
    if (widest >= 8 && widest < 16)
        return closest_centroids_transposed_lanes<8>(transposed, subspaceSizes, subspaceOffsets, subspaceCount,
                                                     clusterCount, point, center, codes);
    return closest_centroids_transposed_lanes<4>(transposed, subspaceSizes, subspaceOffsets, subspaceCount,
                                                 clusterCount, point, center, codes);
}

}  // namespace JV_ISA
