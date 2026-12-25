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

package io.github.jbellis.jvector.vector;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Objects;

import io.github.jbellis.jvector.quantization.ASHQueryProjection;
import io.github.jbellis.jvector.vector.cnative.NativeSimdOps;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorOperators;

/**
 * VectorUtilSupport using Highway kernels and inherited Panama operations.
 */
class NativeVectorUtilSupport extends Panama22VectorUtilSupport
{
    private static final boolean REQUIRE_NATIVE_ASH = "native".equalsIgnoreCase(
            System.getProperty("jvector.vectorization_provider", "").trim());
    public NativeVectorUtilSupport() {}

    /** Select once at provider creation; leave the wide scan and its call site unchanged. */
    static NativeVectorUtilSupport create() {
        return FloatVector.SPECIES_PREFERRED.vectorBitSize() < 256
                ? new NativeVectorUtilSupport128() : new NativeVectorUtilSupport();
    }

    /**
     * Returns the ISA tier that was selected by the native dispatcher at library
     * initialisation time.  Possible values: {@code "avx3_spr"}, {@code "avx3_dl"}, {@code "avx3_vnni"},
     * {@code "avx3"}, {@code "avx2"}, {@code "sse42"}.
     */
    public String getActiveIsa() {
        return NativeSimdOps.jvector_simd_get_active_isa()
                .reinterpret(Long.MAX_VALUE)
                .getString(0);
    }

    @Override
    public String ashQueryProjectionUnsupportedReason(ASHQueryProjection precision) {
        if (!NativeASHProjection.isAvailable()) return super.ashQueryProjectionUnsupportedReason(precision);
        switch (precision) {
            case AUTO:
            case FP32: return null;
            case FP16: return NativeASHFP16Projection.unsupportedReason();
            case INT8: {
                // Mirrors NativeASHProjection.int8(): the Highway kernel unless the add-on is forced.
                boolean forced = System.getenv("JVECTOR_ASH_INT8_ONEDNN") != null;
                if (!forced && NativeASHInt8HighwayProjection.isAvailable()) return null;
                return NativeASHInt8Projection.unsupportedReason();
            }
            default: throw new AssertionError(precision);
        }
    }

    // Bulk scoring: two targets per downcall, with native kernels that are bit-identical to the single-pair ones
    // (they share the loads of q, not the arithmetic), so results do not depend on how a caller groups its targets.
    // An odd last target goes through the single-pair kernel. VectorUtil has checked the lengths.
    //
    // Two targets, not four: the kernel takes three pointers and returns both scores packed in a long, which keeps
    // the JDK's downcall stub under C2's inlining limit (FreqInlineSize, 325 bytes). Once it inlines, the fresh heap
    // segments below are scalar-replaced, as in the single-pair methods, so keep each MemorySegment.ofArray inside
    // the call expression. More pointers make a stub that does not inline, and its segments are then allocated on
    // every call. See the comment above the _x2 kernels in jvector_simd_kernels.cpp. Do not use
    // MemorySegmentVectorFloat.get() instead: it caches a view on the vector, which for a freshly read target is a
    // 72-byte allocation that then stays with the vector.
    //
    // Short vectors on AVX-512 keep single-pair calls: a 512-bit register covers a 128-float vector in eight loads,
    // leaving the shared q loads little to save, and there native single-pair scoring already matches Panama.

    /** Longest vector that keeps single-pair calls on AVX-512. */
    private static final int AVX512_SINGLE_PAIR_MAX_LENGTH = 128;

    /**
     * Whether the native library selected an AVX-512 tier (avx3 or avx3_*). A holder class, so that the library is
     * asked only when bulk scoring first runs, not when this class is constructed, and C2 treats the answer as a
     * constant.
     */
    private static final class Avx512 {
        static final boolean SELECTED = NativeSimdOps.jvector_simd_get_active_isa()
                .reinterpret(Long.MAX_VALUE).getString(0).startsWith("avx3");
    }

    /** Whether bulk scoring of vectors of this length goes pair by pair. */
    private static boolean singlePair(int length) {
        return length <= AVX512_SINGLE_PAIR_MAX_LENGTH && Avx512.SELECTED;
    }

    @Override
    public void dotProduct(VectorFloat<?> q, VectorFloat<?>[] targets, int count, float[] results) {
        float[] qa = array(q);
        int i = 0;
        if (singlePair(qa.length)) {
            for (; i < count; i++) {
                results[i] = dotProduct(q, targets[i]);
            }
            return;
        }
        for (; i + 2 <= count; i += 2) {
            unpack(NativeSimdOps.dot_product_f32_x2(MemorySegment.ofArray(qa), MemorySegment.ofArray(array(targets[i])),
                    MemorySegment.ofArray(array(targets[i + 1])), qa.length), results, i);
        }
        if (i < count) {
            results[i] = dotProduct(q, targets[i]);
        }
    }

    @Override
    public void cosine(VectorFloat<?> q, VectorFloat<?>[] targets, int count, float[] results) {
        float[] qa = array(q);
        int i = 0;
        if (singlePair(qa.length)) {
            for (; i < count; i++) {
                results[i] = cosine(q, targets[i]);
            }
            return;
        }
        for (; i + 2 <= count; i += 2) {
            unpack(NativeSimdOps.cosine_f32_x2(MemorySegment.ofArray(qa), MemorySegment.ofArray(array(targets[i])),
                    MemorySegment.ofArray(array(targets[i + 1])), qa.length), results, i);
        }
        if (i < count) {
            results[i] = cosine(q, targets[i]);
        }
    }

    @Override
    public void squareDistance(VectorFloat<?> q, VectorFloat<?>[] targets, int count, float[] results) {
        float[] qa = array(q);
        int i = 0;
        if (singlePair(qa.length)) {
            for (; i < count; i++) {
                results[i] = squareDistance(q, targets[i]);
            }
            return;
        }
        for (; i + 2 <= count; i += 2) {
            unpack(NativeSimdOps.euclidean_f32_x2(MemorySegment.ofArray(qa), MemorySegment.ofArray(array(targets[i])),
                    MemorySegment.ofArray(array(targets[i + 1])), qa.length), results, i);
        }
        if (i < count) {
            results[i] = squareDistance(q, targets[i]);
        }
    }

    private static float[] array(VectorFloat<?> v) {
        return ((MemorySegmentVectorFloat) v).array();
    }

    /**
     * Writes the two scores an _x2 kernel returns packed in one long: the first target's float bits in the low 32
     * bits, the second's in the high 32. The kernels return a long rather than writing to an output array because
     * an array would be a fourth pointer argument, and a four-pointer stub (408 bytes) is too large to inline.
     * Float.intBitsToFloat reinterprets the bits without conversion, so the results match the single-pair kernels
     * bit for bit.
     */
    private static void unpack(long packed, float[] results, int at) {
        results[at] = Float.intBitsToFloat((int) packed);
        results[at + 1] = Float.intBitsToFloat((int) (packed >>> 32));
    }

    @Override
    public int setBlasThreadsLocal(int threads) {
        return NativeBlasThreads.set(threads);
    }

    /** How BLAS thread counts are applied: an MKL or OpenBLAS setting, or {@code none}. */
    public String getBlasThreadControl() {
        return NativeBlasThreads.description();
    }

    /**
     * Returns the value of {@code JVECTOR_MAX_ISA} that was in effect when the
     * native library was loaded, or {@code null} if the variable was absent or
     * contained an unrecognised value.
     * Possible non-null return values: {@code "avx3_spr"}, {@code "avx3_dl"}, {@code "avx3_vnni"},
     * {@code "avx3"}, {@code "avx2"}, {@code "sse42"}.
     */
    public String getMaxIsaEnv() {
        MemorySegment ptr = NativeSimdOps.jvector_simd_get_max_isa_env();
        if (ptr.address() == 0L) return null;
        return ptr.reinterpret(Long.MAX_VALUE).getString(0);
    }

    @Override
    public boolean tryUpdateKMeansDistances(VectorFloat<?>[] points, VectorFloat<?> centroid,
                                           VectorFloat<?> minima, VectorFloat<?> scratch) {
        if (tryVectorKMeansUpdate(points, centroid, minima, scratch)) return true;
        // Other dimensions: score in Java. The caller's generic loop would make one native call per
        // point, and for small PQ subspaces each call costs more than the distance it computes.
        for (int i = 0; i < points.length; i++) {
            scratch.set(i, super.squareDistance(points[i], 0, centroid, 0, centroid.length()));
        }
        super.minInPlace(minima, scratch);
        return true;
    }

    /** The dedicated 8-float update for this JVM's vector width; false, leaving outputs alone, when it can't run. */
    boolean tryVectorKMeansUpdate(VectorFloat<?>[] points, VectorFloat<?> centroid,
                                  VectorFloat<?> minima, VectorFloat<?> scratch) {
        return NativeKMeansInitialization.update(points, centroid, minima, scratch);
    }

    @Override
    public float nvqMin(VectorFloat<?> vector) {
        return NativeNVQArithmetic.min(vector);
    }

    @Override
    public void nvqScale(VectorFloat<?> vector, float multiplier) {
        NativeNVQArithmetic.scale(vector, multiplier);
    }

    @Override
    public VectorFloat<?> nvqSub(VectorFloat<?> a, VectorFloat<?> b) {
        return NativeNVQArithmetic.sub(a, 0, b, 0, a.length());
    }

    @Override
    public VectorFloat<?> nvqSub(VectorFloat<?> a, int aOffset, VectorFloat<?> b, int bOffset, int length) {
        return NativeNVQArithmetic.sub(a, aOffset, b, bOffset, length);
    }

    @Override
    public float dotProduct(ByteSequence<?> a, ByteSequence<?> b) {
        return NativeSimdOps.dot_product_i8(
                ((MemorySegmentByteSequence) a).get(), (long) a.offset(),
                ((MemorySegmentByteSequence) b).get(), (long) b.offset(),
                (long) a.length());
    }

    @Override
    public int int8DotProduct(byte[] a, int aOffset, byte[] b, int bOffset, int length) {
        java.util.Objects.checkFromIndexSize(aOffset, length, a.length);
        java.util.Objects.checkFromIndexSize(bOffset, length, b.length);
        // Two heap segments keep the downcall small enough to inline, so they are not allocated. The kernel's float
        // result is the exact int up to 2^24, and within float rounding beyond that.
        return (int) NativeSimdOps.dot_product_i8(MemorySegment.ofArray(a), aOffset, MemorySegment.ofArray(b), bOffset, length);
    }

    /**
     * This thread's heap segments over the arrays of its last int8 batch. The downcall takes three segments, which
     * makes it too large for the JIT to inline, so segments made for each call would be allocated; a search or an
     * insert passes the same query and scratch arrays for many batches, so they are reused instead.
     */
    private static final class Int8RowSegments {
        byte[] query, rows;
        int[] out;
        MemorySegment querySegment, rowsSegment, outSegment;
    }

    private static final ThreadLocal<Int8RowSegments> INT8_ROW_SEGMENTS = ThreadLocal.withInitial(Int8RowSegments::new);

    @Override
    public void int8DotProducts(byte[] query, int queryOffset, byte[] rows, int stride, int count, int length, int[] out) {
        VectorUtilSupport.checkInt8Rows(query, queryOffset, rows, stride, count, length, out);
        if (count == 0) return;
        var s = INT8_ROW_SEGMENTS.get();
        if (s.query != query) {
            s.query = query;
            s.querySegment = MemorySegment.ofArray(query);
        }
        if (s.rows != rows) {
            s.rows = rows;
            s.rowsSegment = MemorySegment.ofArray(rows);
        }
        if (s.out != out) {
            s.out = out;
            s.outSegment = MemorySegment.ofArray(out);
        }
        NativeSimdOps.dot_rows_i8(s.querySegment, queryOffset, s.rowsSegment, stride, count, length, s.outSegment);
    }

    @Override
    public void nearestAffineInt8(byte[] vectors, int vectorStride, int[] queries, int queryCount, byte[] rows, int stride,
                                  int dimension, int first, int count, float[] bars, int[] hitCounts, int[] hitRows, float[] hitDistances) {
        VectorUtilSupport.checkNearestAffineInt8(vectors, vectorStride, queries, queryCount, rows, stride, dimension, first, count, bars, hitCounts, hitRows, hitDistances);
        if (queryCount == 0 || count == 0) return;
        NativeSimdOps.nearest_aint8(MemorySegment.ofArray(vectors), vectorStride, MemorySegment.ofArray(queries), queryCount,
                                    MemorySegment.ofArray(rows), stride, dimension, first, count, MemorySegment.ofArray(bars), MemorySegment.ofArray(hitCounts),
                                    MemorySegment.ofArray(hitRows), MemorySegment.ofArray(hitDistances));
    }

    @Override
    public void affineInt8Distances(byte[] query, int queryOffset, byte[][] arrays, long[] where, int count, int dimension,
                                    long[] next, int nextCount, float[] distances) {
        VectorUtilSupport.checkAffineInt8Distances(query, queryOffset, arrays, where, count, dimension, next, nextCount, distances);
        if (count == 0) return;
        NativeSimdOps.distances_aint8(MemorySegment.ofArray(query), queryOffset, MemorySegment.ofArray(arrays[0]), MemorySegment.ofArray(arrays[1]),
                                      MemorySegment.ofArray(arrays[2]), MemorySegment.ofArray(arrays[3]), MemorySegment.ofArray(where), count, dimension,
                                      MemorySegment.ofArray(next), nextCount, MemorySegment.ofArray(distances));
    }

    @Override
    public float squareDistance(ByteSequence<?> a, ByteSequence<?> b) {
        return NativeSimdOps.euclidean_i8(
                ((MemorySegmentByteSequence) a).get(), (long) a.offset(),
                ((MemorySegmentByteSequence) b).get(), (long) b.offset(),
                (long) a.length());
    }

    @Override
    public float cosine(ByteSequence<?> a, ByteSequence<?> b) {
        return NativeSimdOps.cosine_i8(
                ((MemorySegmentByteSequence) a).get(), (long) a.offset(),
                ((MemorySegmentByteSequence) b).get(), (long) b.offset(),
                (long) a.length());
    }

    @Override
    public AshProjection prepareAshProjection(float[][] matrix) {
        return NativeASHProjection.isAvailable()
                ? NativeASHFP32BatchProjection.prepare(new NativeASHProjection(matrix)) : super.prepareAshProjection(matrix);
    }

    @Override
    public float ashSymmetricDot(long[] aBits, byte[] aCodes, long[] bBits, byte[] bCodes,
                                 int dimensions, int bits) {
        return NativeASHSymmetricKernels.hasPairKernel()
                ? NativeASHSymmetricKernels.dot(aBits, aCodes, bBits, bCodes, dimensions, bits)
                : super.ashSymmetricDot(aBits, aCodes, bBits, bCodes, dimensions, bits);
    }

    @Override
    public float ashSymmetricBinaryDotAt(long[] aBits, int aOffset, long[] bBits, int bOffset, int dimensions) {
        return NativeASHSymmetricKernels.hasPairKernel()
                ? NativeASHSymmetricKernels.binaryDotAt(aBits, aOffset, bBits, bOffset, dimensions)
                : super.ashSymmetricBinaryDotAt(aBits, aOffset, bBits, bOffset, dimensions);
    }

    @Override
    public float ashSymmetricDotAt(byte[] aCodes, int aOffset, byte[] bCodes, int bOffset,
                                   int dimensions, int bits) {
        // The native kernels take 2- and 4-bit codes; Panama decodes the other widths.
        return NativeASHSymmetricKernels.hasPairKernel() && (bits == 2 || bits == 4)
                ? NativeASHSymmetricKernels.dotAt(aCodes, aOffset, bCodes, bOffset, dimensions, bits)
                : super.ashSymmetricDotAt(aCodes, aOffset, bCodes, bOffset, dimensions, bits);
    }

    @Override
    public boolean supportsAshSymmetricDotRows() {
        return NativeASHSymmetricKernels.hasRowsKernel();
    }

    @Override
    public void ashSymmetricDotRows(byte[] query, int queryOffset, byte[] rows, int stride, int count,
                                    int dimensions, int bits, float[] out) {
        if (NativeASHSymmetricKernels.hasRowsKernel() && (bits == 2 || bits == 4))
            NativeASHSymmetricKernels.dotRows(query, queryOffset, rows, stride, count, dimensions, bits, out);
        else super.ashSymmetricDotRows(query, queryOffset, rows, stride, count, dimensions, bits, out);
    }

    @Override
    public void ashSymmetricLutScore(byte[] codes, int groups, int stride, int lane, int count,
                                     short[] lut, float[] out, int outOffset) {
        if (NativeASHSymmetricKernels.hasLutKernel())
            NativeASHSymmetricKernels.scoreLut(codes, groups, stride, lane, count, lut, out, outOffset);
        else super.ashSymmetricLutScore(codes, groups, stride, lane, count, lut, out, outOffset);
    }

    @Override
    public boolean supportsAshNeighborhoodScoring() {
        return NativeASHKernels.isAvailable();
    }

    @Override
    public boolean supportsNativeAshCanonicalLutScoring() { return NativeASHKernels.isCanonicalLutAvailable(); }

    @Override
    public boolean supportsNativeAshTwoBitProjectionDot() { return NativeASHKernels.isTwoBitDotAvailable(); }

    /** Native 2- and 4-bit dots read the query directly; keep them rather than the Panama prepared kernel. */
    @Override
    public float[] ashPrepareProjectionQuery(float[] query, int dimensions, int bitsPerDimension) {
        boolean nativeDot = bitsPerDimension == 2 ? NativeASHKernels.isTwoBitDotAvailable()
                : bitsPerDimension == 4 && NativeASHKernels.isFourBitDotAvailable();
        return nativeDot ? null : super.ashPrepareProjectionQuery(query, dimensions, bitsPerDimension);
    }

    @Override
    public void requireNativeAshSingleScoring(int bitsPerDimension) {
        if (bitsPerDimension == 2
                && (NativeASHKernels.isTwoBitDotAvailable() || NativeASHKernels.isCanonicalLutAvailable())) return;
        if (bitsPerDimension == 4 && NativeASHKernels.isFourBitDotAvailable()) return;
        throw new IllegalStateException("Required native ASH single scorer is unavailable for b="
                + bitsPerDimension + (bitsPerDimension == 2
                ? " (ash_canonical_lut_dot_f32)" : " (ash_projection_dot_4bit_f32)"));
    }

    @Override
    public float ashProjectionDot(float[] query, byte[] code, int codeOffset, int dimensions, int bitsPerDimension) {
        if (bitsPerDimension == 4 && NativeASHKernels.isFourBitDotAvailable()) {
            return NativeASHKernels.dotFourBit(query, code, codeOffset, dimensions);
        }
        if (bitsPerDimension == 2 && NativeASHKernels.isTwoBitDotAvailable()) {
            return NativeASHKernels.dotTwoBit(query, code, codeOffset, dimensions);
        }
        if (REQUIRE_NATIVE_ASH) {
            requireNativeAshSingleScoring(bitsPerDimension);
            if (bitsPerDimension == 2)
                throw new IllegalStateException("Native b=2 scoring requires its prepared LUT; use ASHScorer");
        }
        return super.ashProjectionDot(query, code, codeOffset, dimensions, bitsPerDimension);
    }

    @Override
    public boolean supportsAshCanonicalLutScoring() {
        return NativeASHKernels.isCanonicalLutAvailable();
    }

    @Override
    public float ashCanonicalLutDot(byte[] code, int codeOffset, int groups, float[] lut) {
        return NativeASHKernels.dotCanonical(code, codeOffset, groups, lut);
    }

    @Override
    public String ashKernelDescription() {
        String neighborhood = supportsAshNeighborhoodScoring()
                ? "Highway native, ISA=" + getActiveIsa()
                : "unavailable; using Java LUT";
        return super.ashKernelDescription() + "; C=1 whole-neighborhood=" + neighborhood
                + "; dense projection=" + (NativeASHProjection.isAvailable() ? "Highway" : "Java")
                + "; symmetric pair=" + (NativeASHSymmetricKernels.hasPairKernel() ? "Highway" : "Java")
                + "; symmetric LUT=" + (NativeASHSymmetricKernels.hasLutKernel() ? "Highway" : "Java")
                + "; INT8 offset-binary neighborhood=" + (supportsAshInt8NeighborhoodScoring() ? "Highway" : "Java")
                + "; INT8 query projection=" + (NativeASHInt8HighwayProjection.isAvailable()
                        ? "Highway" + (System.getenv("JVECTOR_ASH_INT8_ONEDNN") != null ? " (oneDNN forced)" : "")
                        : "oneDNN add-on if built");
    }

    @Override
    public void ashScoreNeighborhood(byte[] codes, int groups, int blockSize, int capacity,
                                     float[] lut, float landmarkDot, float[] out) {
        NativeASHKernels.scoreNeighborhood(codes, groups, blockSize, capacity, lut, landmarkDot, 0f, out);
    }

    @Override
    public boolean supportsAshInt8NeighborhoodScoring() {
        return NativeASHKernels.isInt8NeighborhoodAvailable();
    }

    @Override
    public void ashScoreNeighborhoodInt8(byte[] codes, int bits, int units, int blockSize, int capacity,
                                         byte[] q, float invScale, float center, float landmarkDot, float[] out) {
        NativeASHKernels.scoreNeighborhoodInt8(codes, bits, units, blockSize, capacity, q, invScale, center,
                landmarkDot, 0f, out);
    }

    @Override
    public boolean supportsAshEuclideanNeighborhoodScoring() {
        return NativeASHKernels.isEuclideanAvailable();
    }

    @Override
    public void ashScoreNeighborhoodEuclidean(byte[] codes, int groups, int blockSize, int capacity, float[] lut,
                                              float landmarkDot, float squaredDistancePerEstimate, float[] out) {
        NativeASHKernels.scoreNeighborhood(codes, groups, blockSize, capacity, lut, landmarkDot,
                euclideanFactor(squaredDistancePerEstimate), out);
    }

    @Override
    public void ashScoreNeighborhoodInt8Euclidean(byte[] codes, int bits, int units, int blockSize, int capacity,
                                                  byte[] q, float invScale, float center, float landmarkDot,
                                                  float squaredDistancePerEstimate, float[] out) {
        NativeASHKernels.scoreNeighborhoodInt8(codes, bits, units, blockSize, capacity, q, invScale, center,
                landmarkDot, euclideanFactor(squaredDistancePerEstimate), out);
    }

    /** Zero selects the DOT_PRODUCT kernels, so a EUCLIDEAN factor must be negative. */
    private static float euclideanFactor(float squaredDistancePerEstimate) {
        if (!(squaredDistancePerEstimate < 0f) || Float.isInfinite(squaredDistancePerEstimate)) {
            throw new IllegalArgumentException("A EUCLIDEAN factor must be negative and finite");
        }
        return squaredDistancePerEstimate;
    }

    @Override
    public float assembleAndSum(VectorFloat<?> data, int dataBase, ByteSequence<?> baseOffsets) {
        return assembleAndSum(data, dataBase, baseOffsets, 0, baseOffsets.length());
    }

    @Override
    public float assembleAndSum(VectorFloat<?> data, int dataBase, ByteSequence<?> baseOffsets, int baseOffsetsOffset, int baseOffsetsLength)
    {
        assert baseOffsets.offset() == 0 : "Base offsets are expected to have an offset of 0. Found: " + baseOffsets.offset();
        // baseOffsets is a pointer into a PQ chunk - we need to index into it by baseOffsetsOffset and provide baseOffsetsLength to the native code
        return NativeSimdOps.assemble_and_sum_f32(((MemorySegmentVectorFloat) data).get(), dataBase, ((MemorySegmentByteSequence) baseOffsets).get(), baseOffsetsOffset, (long) baseOffsetsLength);
    }

    @Override
    public int[] gatherScratch() {
        return null; // the native kernels need none
    }

    @Override
    public int gatherScratchLength() {
        return 0;
    }

    @Override
    public float assembleAndSum(VectorFloat<?> data, int dataBase, ByteSequence<?> baseOffsets, int baseOffsetsOffset,
                                int baseOffsetsLength, int[] scratch) {
        // the native kernel needs no scratch
        return assembleAndSum(data, dataBase, baseOffsets, baseOffsetsOffset, baseOffsetsLength);
    }

    private static void checkSameLength(VectorFloat<?> v1, VectorFloat<?> v2) {
        if (v1.length() != v2.length()) {
            throw new IllegalArgumentException("Vectors must have the same length");
        }
    }

    @Override
    public void addInPlace(VectorFloat<?> v1, VectorFloat<?> v2) {
        checkSameLength(v1, v2);
        NativeSimdOps.add_in_place_f32(((MemorySegmentVectorFloat) v1).get(), ((MemorySegmentVectorFloat) v2).get(), v1.length());
    }

    @Override
    public void addInPlace(VectorFloat<?> v1, float value) {
        NativeSimdOps.add_scalar_in_place_f32(((MemorySegmentVectorFloat) v1).get(), value, v1.length());
    }

    @Override
    public void scale(VectorFloat<?> vector, float multiplier) {
        NativeSimdOps.scale_f32(((MemorySegmentVectorFloat) vector).get(), multiplier, vector.length());
    }

    @Override
    public void subInPlace(VectorFloat<?> v1, VectorFloat<?> v2) {
        checkSameLength(v1, v2);
        NativeSimdOps.sub_in_place_f32(((MemorySegmentVectorFloat) v1).get(), ((MemorySegmentVectorFloat) v2).get(), v1.length());
    }

    @Override
    public void subInPlace(VectorFloat<?> vector, float value) {
        NativeSimdOps.sub_scalar_in_place_f32(((MemorySegmentVectorFloat) vector).get(), value, vector.length());
    }

    @Override
    public VectorFloat<?> sub(VectorFloat<?> a, VectorFloat<?> b) {
        return sub(a, 0, b, 0, a.length());
    }

    @Override
    public VectorFloat<?> sub(VectorFloat<?> a, float value) {
        return sub(a, 0, value, a.length());
    }

    @Override
    public VectorFloat<?> sub(VectorFloat<?> a, int aOffset, VectorFloat<?> b, int bOffset, int length) {
        Objects.checkFromIndexSize(aOffset, length, a.length());
        Objects.checkFromIndexSize(bOffset, length, b.length());
        VectorFloat<?> res = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(length);
        NativeSimdOps.sub_f32(
                ((MemorySegmentVectorFloat) a).get(), aOffset,
                ((MemorySegmentVectorFloat) b).get(), bOffset,
                ((MemorySegmentVectorFloat) res).get(), length);
        return res;
    }

    @Override
    public VectorFloat<?> sub(VectorFloat<?> a, int aOffset, float value, int length) {
        Objects.checkFromIndexSize(aOffset, length, a.length());
        VectorFloat<?> res = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(length);
        NativeSimdOps.sub_scalar_f32(
                ((MemorySegmentVectorFloat) a).get(), aOffset,
                value,
                ((MemorySegmentVectorFloat) res).get(), length);
        return res;
    }

    @Override
    public float max(VectorFloat<?> v) {
        return NativeSimdOps.max_f32(((MemorySegmentVectorFloat) v).get(), v.length());
    }

    @Override
    public float min(VectorFloat<?> v) {
        return NativeSimdOps.min_f32(((MemorySegmentVectorFloat) v).get(), v.length());
    }

    @Override
    public void minInPlace(VectorFloat<?> v1, VectorFloat<?> v2) {
        checkSameLength(v1, v2);
        NativeSimdOps.min_in_place_f32(((MemorySegmentVectorFloat) v1).get(), ((MemorySegmentVectorFloat) v2).get(), v1.length());
    }

    @Override
    public float sum(VectorFloat<?> vector) {
        return NativeSimdOps.sum_f32(((MemorySegmentVectorFloat) vector).get(), vector.length());
    }

    @Override
    public int hammingDistance(long[] a, long[] b) {
        Objects.checkFromIndexSize(0, a.length, b.length);
        return super.hammingDistance(a, b);
    }

    @Override
    public float pqCodePairSimilarity(boolean dot, VectorFloat<?> codebooks, int clusterCount,
                                      int[] subspaceOffsets, int[] subspaceWidths, int minWidth, int maxWidth, int[] dimBase,
                                      ByteSequence<?> code1, int offset1, ByteSequence<?> code2, int offset2) {
        // Padded layouts take one native call per pair; 1-float layouts keep the Panama gather, which is as fast.
        // The type checks are defensive: this provider's own codes are always segment-backed.
        if (minWidth != maxWidth || (minWidth & 1) != 0
                || !(code1 instanceof MemorySegmentByteSequence) || !(code2 instanceof MemorySegmentByteSequence)) {
            return super.pqCodePairSimilarity(dot, codebooks, clusterCount, subspaceOffsets, subspaceWidths,
                    minWidth, maxWidth, dimBase, code1, offset1, code2, offset2);
        }
        // Cheap checks: the native loop reads subspaceOffsets.length bytes of each code.
        assert offset1 >= 0 && offset1 + subspaceOffsets.length <= code1.length() : "code1 too short";
        assert offset2 >= 0 && offset2 + subspaceOffsets.length <= code2.length() : "code2 too short";
        // The codebooks live with the model, so their cached view is made once.
        return NativeSimdOps.pq_code_pair_f32(((MemorySegmentVectorFloat) codebooks).get(),
                clusterCount, minWidth, subspaceOffsets.length,
                ((MemorySegmentByteSequence) code1).get(), offset1,
                ((MemorySegmentByteSequence) code2).get(), offset2,
                dot ? 1 : 0);
    }

    /** 1-float subspaces: the Panama gather, loading this provider's memory-segment codes in its own body. */
    @Override
    protected float pairOneFloat(boolean dot, float[] cb, int[] dimBase,
                                 ByteSequence<?> code1, int offset1, ByteSequence<?> code2, int offset2) {
        if (!(code1 instanceof MemorySegmentByteSequence) || !(code2 instanceof MemorySegmentByteSequence)) {
            return super.pairOneFloat(dot, cb, dimBase, code1, offset1, code2, offset2);
        }
        return pairGatherOneFloat(dot, cb, dimBase, PAIR_INDICES.get(), ((MemorySegmentByteSequence) code1).get(), offset1,
                                  ((MemorySegmentByteSequence) code2).get(), offset2);
    }

    /** As Panama's 1-float gather, with the codes loaded from memory segments. */
    private static float pairGatherOneFloat(boolean dot, float[] cb, int[] dimBase, int[] indices,
                                            MemorySegment c1, int o1, MemorySegment c2, int o2) {
        int dim = dimBase.length;
        FloatVector acc = FloatVector.zero(PAIR_FLOATS), d;
        int j = 0;
        for (; j + PAIR_LANES <= dim; j += PAIR_LANES) {
            IntVector lanesBase = IntVector.fromArray(PAIR_INTS, dimBase, j);
            ((IntVector) ByteVector.fromMemorySegment(PAIR_BYTES, c1, o1 + j, ByteOrder.LITTLE_ENDIAN)
                    .convertShape(VectorOperators.B2I, PAIR_INTS, 0))
                    .lanewise(VectorOperators.AND, PAIR_BYTE_MASK).lanewise(VectorOperators.ADD, lanesBase).intoArray(indices, 0);
            ((IntVector) ByteVector.fromMemorySegment(PAIR_BYTES, c2, o2 + j, ByteOrder.LITTLE_ENDIAN)
                    .convertShape(VectorOperators.B2I, PAIR_INTS, 0))
                    .lanewise(VectorOperators.AND, PAIR_BYTE_MASK).lanewise(VectorOperators.ADD, lanesBase).intoArray(indices, PAIR_LANES);
            FloatVector x = FloatVector.fromArray(PAIR_FLOATS, cb, 0, indices, 0);
            FloatVector y = FloatVector.fromArray(PAIR_FLOATS, cb, 0, indices, PAIR_LANES);
            if (dot) {
                acc = x.lanewise(VectorOperators.FMA, y, acc);
            } else {
                d = x.lanewise(VectorOperators.SUB, y);
                acc = d.lanewise(VectorOperators.FMA, d, acc);
            }
        }
        float tail = 0;
        for (; j < dim; j++) {
            float x = cb[dimBase[j] + Byte.toUnsignedInt(c1.get(ValueLayout.JAVA_BYTE, o1 + j))];
            float y = cb[dimBase[j] + Byte.toUnsignedInt(c2.get(ValueLayout.JAVA_BYTE, o2 + j))];
            tail += dot ? x * y : (x - y) * (x - y);
        }
        return acc.reduceLanes(VectorOperators.ADD) + tail;
    }

    @Override
    public float assembleAndSumPQ(
            VectorFloat<?> codebookPartialSums,
            int subspaceCount,                  // = M
            ByteSequence<?> vector1Ordinals,
            int vector1OrdinalOffset,
            ByteSequence<?> vector2Ordinals,
            int vector2OrdinalOffset,
            int clusterCount                    // = k
    ) {
        assert vector1Ordinals.offset() == 0 : "vector1Ordinals offset must be 0. Found: " + vector1Ordinals.offset();
        assert vector2Ordinals.offset() == 0 : "vector2Ordinals offset must be 0. Found: " + vector2Ordinals.offset();
        return NativeSimdOps.assemble_and_sum_pq_f32(
                ((MemorySegmentVectorFloat) codebookPartialSums).get(),
                (long) subspaceCount,
                ((MemorySegmentByteSequence) vector1Ordinals).get(), vector1OrdinalOffset,
                ((MemorySegmentByteSequence) vector2Ordinals).get(), vector2OrdinalOffset,
                clusterCount);
    }

    @Override
    public float pqDecodedCosineSimilarity(ByteSequence<?> encoded, int clusterCount, VectorFloat<?> partialSums, VectorFloat<?> aMagnitude, float bMagnitude) {
        return pqDecodedCosineSimilarity(encoded, 0, encoded.length(), clusterCount, partialSums, aMagnitude, bMagnitude);
    }

    @Override
    public float pqDecodedCosineSimilarity(ByteSequence<?> encoded, int encodedOffset, int encodedLength, int clusterCount, VectorFloat<?> partialSums, VectorFloat<?> aMagnitude, float bMagnitude) {
        assert encoded.offset() == 0 : "Bulk shuffle shuffles are expected to have an offset of 0. Found: " + encoded.offset();
        // encoded is a pointer into a PQ chunk - we need to index into it by encodedOffset and provide encodedLength to the native code
        return NativeSimdOps.pq_decoded_cosine_similarity_f32(((MemorySegmentByteSequence) encoded).get(), encodedOffset, (long) encodedLength, clusterCount, ((MemorySegmentVectorFloat) partialSums).get(), ((MemorySegmentVectorFloat) aMagnitude).get(), bMagnitude);
    }

    @Override
    public float pqDecodedCosineSimilarity(ByteSequence<?> encoded, int encodedOffset, int encodedLength, int clusterCount,
                                           VectorFloat<?> partialSums, VectorFloat<?> aMagnitude, float bMagnitude, int[] scratch) {
        // the native kernel needs no scratch
        return pqDecodedCosineSimilarity(encoded, encodedOffset, encodedLength, clusterCount, partialSums, aMagnitude, bMagnitude);
    }

    @Override
    public float squareDistance(VectorFloat<?> v1, VectorFloat<?> v2) {
        return squareDistance(v1, 0, v2, 0, v1.length());
    }

    @Override
    public float squareDistance(VectorFloat<?> v1, int v1offset, VectorFloat<?> v2, int v2offset, int length) {
        return NativeSimdOps.euclidean_f32(MemorySegment.ofArray(((MemorySegmentVectorFloat) v1).array()), v1offset,
                                          MemorySegment.ofArray(((MemorySegmentVectorFloat) v2).array()), v2offset,
                                          length);
    }

    @Override
    public float cosine(VectorFloat<?> v1, VectorFloat<?> v2) {
        return cosine(v1, 0, v2, 0, v1.length());
    }

    @Override
    public float cosine(VectorFloat<?> v1, int v1offset, VectorFloat<?> v2, int v2offset, int length) {
        return NativeSimdOps.cosine_f32(MemorySegment.ofArray(((MemorySegmentVectorFloat) v1).array()), v1offset,
                                       MemorySegment.ofArray(((MemorySegmentVectorFloat) v2).array()), v2offset,
                                       length);
    }

    @Override
    public float dotProduct(VectorFloat<?> v1, VectorFloat<?> v2) {
        return dotProduct(v1, 0, v2, 0, v1.length());
    }

    @Override
    public float dotProduct(VectorFloat<?> v1, int v1offset, VectorFloat<?> v2, int v2offset, int length) {
        return NativeSimdOps.dot_product_f32(MemorySegment.ofArray(((MemorySegmentVectorFloat) v1).array()), v1offset,
                                             MemorySegment.ofArray(((MemorySegmentVectorFloat) v2).array()), v2offset,
                                             length);
    }

    @Override
    public int tryClosestCentroid(VectorFloat<?> point, int pointOffset,
                               VectorFloat<?> centroids, int centroidCount, int dimension) {
        if (centroidCount <= 0) {
            throw new IllegalArgumentException("centroidCount must be positive");
        }
        java.util.Objects.checkFromIndexSize(pointOffset, dimension, point.length());
        if ((long) centroidCount * dimension > centroids.length()) {
            throw new IndexOutOfBoundsException("centroids do not contain centroidCount vectors");
        }
        // Uncached heap segments, as for the f32 distances, so encoding retains no views. The JIT removes these
        // short-lived views.
        return NativeSimdOps.closest_centroid_f32(
                MemorySegment.ofArray(((MemorySegmentVectorFloat) point).array()), pointOffset,
                MemorySegment.ofArray(((MemorySegmentVectorFloat) centroids).array()), centroidCount, dimension);
    }

    @Override
    public boolean tryScaleTo(VectorFloat<?> source, VectorFloat<?> destination,
                              int destinationOffset, float multiplier) {
        java.util.Objects.checkFromIndexSize(destinationOffset, source.length(), destination.length());
        var src = ((MemorySegmentVectorFloat) source).get();
        var dst = ((MemorySegmentVectorFloat) destination).get();
        if (src.asOverlappingSlice(dst).isPresent()) {
            throw new IllegalArgumentException("Source and destination storage must not overlap");
        }
        NativeSimdOps.scale_to_f32(src, dst, destinationOffset, multiplier, source.length());
        return true;
    }

    @Override
    public boolean trySubtractAddInPlace(VectorFloat<?> oldSum, VectorFloat<?> newSum,
                                        VectorFloat<?> point) {
        if (oldSum.length() != point.length() || newSum.length() != point.length()) {
            throw new IllegalArgumentException("Cluster sums and point must have equal lengths");
        }
        var oldSegment = ((MemorySegmentVectorFloat) oldSum).get();
        var newSegment = ((MemorySegmentVectorFloat) newSum).get();
        var pointSegment = ((MemorySegmentVectorFloat) point).get();
        if (oldSegment.asOverlappingSlice(newSegment).isPresent()
                || oldSegment.asOverlappingSlice(pointSegment).isPresent()
                || newSegment.asOverlappingSlice(pointSegment).isPresent()) {
            throw new IllegalArgumentException("Cluster sums and point storage must not overlap");
        }
        NativeSimdOps.subtract_add_in_place_f32(oldSegment, newSegment, pointSegment, point.length());
        return true;
    }

    /** The whole table in one downcall, with the same transposed-codebook kernel as Panama's, written in C. */
    @Override
    public void calculatePartialSumsTransposed(VectorFloat<?> transposed, int[] subspaceSizes, int[] subspaceOffsets,
                                               int clusterCount, VectorFloat<?> query, VectorFloat<?> center,
                                               VectorSimilarityFunction vsf, VectorFloat<?> partialSums) {
        int dot;
        switch (vsf) {
            case DOT_PRODUCT: dot = 1; break;
            case EUCLIDEAN: dot = 0; break;
            default: throw new UnsupportedOperationException("Unsupported similarity function " + vsf);
        }
        int subspaces = subspaceSizes.length;
        long dimension = 0; // long, so a huge size plus offset cannot wrap past the checks below
        if (subspaceOffsets.length != subspaces) throw new IllegalArgumentException("subspace sizes and offsets differ in length");
        for (int m = 0; m < subspaces; m++) {
            if (subspaceSizes[m] < 0 || subspaceOffsets[m] < 0) throw new IllegalArgumentException("negative subspace size or offset");
            dimension = Math.max(dimension, (long) subspaceSizes[m] + subspaceOffsets[m]);
        }
        Objects.checkFromIndexSize(0, dimension, query.length());
        Objects.checkFromIndexSize(0, dimension, center.length());
        Objects.checkFromIndexSize(0, (long) clusterCount * dimension, transposed.length());
        Objects.checkFromIndexSize(0, (long) clusterCount * subspaces, partialSums.length());
        // A critical downcall, like every binding here, so a GC safepoint waits until it returns. This one runs
        // clusterCount * dimension multiply-adds per query, still far shorter than a GC pause.
        NativeSimdOps.calculate_partial_sums_transposed_f32(((MemorySegmentVectorFloat) transposed).get(),
                MemorySegment.ofArray(subspaceSizes), MemorySegment.ofArray(subspaceOffsets), subspaces, clusterCount,
                ((MemorySegmentVectorFloat) query).get(), ((MemorySegmentVectorFloat) center).get(), dot,
                ((MemorySegmentVectorFloat) partialSums).get());
    }

    /** One downcall per point, with the same transposed-codebook kernel as Panama's, written in C. */
    @Override
    public float closestCentroidsTransposed(VectorFloat<?> transposed, int[] subspaceSizes, int[] subspaceOffsets,
                                            int clusterCount, VectorFloat<?> point, VectorFloat<?> center,
                                            ByteSequence<?> codes) {
        if (!(codes instanceof MemorySegmentByteSequence)) {
            return super.closestCentroidsTransposed(transposed, subspaceSizes, subspaceOffsets, clusterCount, point,
                                                    center, codes);
        }
        int subspaces = subspaceSizes.length;
        long dimension = 0; // long, so a huge size plus offset cannot wrap past the checks below
        if (subspaceOffsets.length != subspaces) throw new IllegalArgumentException("subspace sizes and offsets differ in length");
        if (clusterCount <= 0 || clusterCount > 256) throw new IllegalArgumentException("clusterCount must be in [1, 256]");
        for (int m = 0; m < subspaces; m++) {
            if (subspaceSizes[m] < 0 || subspaceOffsets[m] < 0) throw new IllegalArgumentException("negative subspace size or offset");
            dimension = Math.max(dimension, (long) subspaceSizes[m] + subspaceOffsets[m]);
        }
        Objects.checkFromIndexSize(0, dimension, point.length());
        Objects.checkFromIndexSize(0, dimension, center.length());
        Objects.checkFromIndexSize(0, (long) clusterCount * dimension, transposed.length());
        Objects.checkFromIndexSize(0, subspaces, codes.length());
        // A critical downcall: clusterCount * dimension multiply-adds per point, far shorter than a GC pause.
        return NativeSimdOps.closest_centroids_transposed_f32(((MemorySegmentVectorFloat) transposed).get(),
                MemorySegment.ofArray(subspaceSizes), MemorySegment.ofArray(subspaceOffsets), subspaces, clusterCount,
                ((MemorySegmentVectorFloat) point).get(), ((MemorySegmentVectorFloat) center).get(),
                ((MemorySegmentByteSequence) codes).get());
    }

    @Override
    public void calculatePartialSums(VectorFloat<?> codebook, int codebookIndex, int size, int clusterCount, VectorFloat<?> query, int queryOffset, VectorSimilarityFunction vsf, VectorFloat<?> partialSums) {
        var nativeCodebook = ((MemorySegmentVectorFloat) codebook).get();
        var nativeQuery = ((MemorySegmentVectorFloat) query).get();
        var nativePartialSums = ((MemorySegmentVectorFloat) partialSums).get();
        switch (vsf) {
            case EUCLIDEAN -> NativeSimdOps.calculate_partial_sums_euclidean_f32(nativeCodebook, codebookIndex, (long) size, clusterCount, nativeQuery, queryOffset, nativePartialSums);
            case DOT_PRODUCT -> NativeSimdOps.calculate_partial_sums_dot_f32(nativeCodebook, codebookIndex, (long) size, clusterCount, nativeQuery, queryOffset, nativePartialSums);
            default -> throw new UnsupportedOperationException("Unsupported similarity function " + vsf);
        }
    }

    @Override
    public void calculatePartialSelfMagnitudes(VectorFloat<?> codebook, int codebookIndex, int size, int clusterCount, VectorFloat<?> partialMagnitudes) {
        NativeSimdOps.calculate_partial_sums_self_magnitude_f32(
                ((MemorySegmentVectorFloat) codebook).get(),
                codebookIndex,
                (long) size,
                clusterCount,
                ((MemorySegmentVectorFloat) partialMagnitudes).get());
    }

    @Override
    public void nvqShuffleQueryInPlace8bit(VectorFloat<?> vector) {
        NativeSimdOps.nvq_shuffle_query_in_place_8bit(
                ((MemorySegmentVectorFloat) vector).get(),
                (long) vector.length());
    }

    @Override
    public void nvqQuantize8bit(VectorFloat<?> vector, float alpha, float x0, float minValue, float maxValue, ByteSequence<?> destination) {
        NativeSimdOps.nvq_quantize_8bit(
                ((MemorySegmentVectorFloat) vector).get(),
                (long) vector.length(),
                alpha, x0, minValue, maxValue,
                ((MemorySegmentByteSequence) destination).get());
    }

    @Override
    public float tryNvqGrowthRate(VectorFloat<?> vector, float minValue, float maxValue, int nBits) {
        if (nBits != 8) return Float.NaN;
        return NativeSimdOps.nvq_growth_rate(((MemorySegmentVectorFloat) vector).get(),
                                            vector.length(), minValue, maxValue, nBits);
    }

    @Override
    public float nvqLoss(VectorFloat<?> vector, float alpha, float x0, float minValue, float maxValue, int nBits) {
        return NativeSimdOps.nvq_loss(
                ((MemorySegmentVectorFloat) vector).get(),
                (long) vector.length(),
                alpha, x0, minValue, maxValue, nBits);
    }

    @Override
    public float nvqUniformLoss(VectorFloat<?> vector, float minValue, float maxValue, int nBits) {
        return NativeSimdOps.nvq_uniform_loss(
                ((MemorySegmentVectorFloat) vector).get(),
                (long) vector.length(),
                minValue, maxValue, nBits);
    }

    @Override
    public float nvqSquareL2Distance8bit(VectorFloat<?> vector, ByteSequence<?> quantizedVector,
                                         float alpha, float x0, float minValue, float maxValue) {
        return NativeSimdOps.nvq_square_l2_distance_8bit(
                ((MemorySegmentVectorFloat) vector).get(),
                ((MemorySegmentByteSequence) quantizedVector).get(),
                (long) vector.length(),
                alpha, x0, minValue, maxValue);
    }

    @Override
    public float nvqDotProduct8bit(VectorFloat<?> vector, ByteSequence<?> quantizedVector,
                                   float alpha, float x0, float minValue, float maxValue) {
        return NativeSimdOps.nvq_dot_product_8bit(
                ((MemorySegmentVectorFloat) vector).get(),
                ((MemorySegmentByteSequence) quantizedVector).get(),
                (long) vector.length(),
                alpha, x0, minValue, maxValue);
    }

    @Override
    public boolean supportsNvqCosine8bitPacked() { return true; }

    @Override
    public long nvqCosine8bitPacked(VectorFloat<?> vector, ByteSequence<?> quantizedVector,
                                    float alpha, float x0, float minValue, float maxValue,
                                    VectorFloat<?> centroid) {
        return NativeSimdOps.nvq_cosine_8bit_packed(
                ((MemorySegmentVectorFloat) vector).get(),
                ((MemorySegmentByteSequence) quantizedVector).get(),
                (long) vector.length(), alpha, x0, minValue, maxValue,
                ((MemorySegmentVectorFloat) centroid).get());
    }

    @Override
    public float[] nvqCosine8bit(VectorFloat<?> vector, ByteSequence<?> quantizedVector,
                                 float alpha, float x0, float minValue, float maxValue,
                                 VectorFloat<?> centroid) {
        long packed = NativeSimdOps.nvq_cosine_8bit_packed(
                ((MemorySegmentVectorFloat) vector).get(),
                ((MemorySegmentByteSequence) quantizedVector).get(),
                (long) vector.length(),
                alpha, x0, minValue, maxValue,
                ((MemorySegmentVectorFloat) centroid).get());
        float sum  = Float.intBitsToFloat((int)(packed & 0xFFFFFFFFL));
        float bMag = Float.intBitsToFloat((int)(packed >>> 32));
        return new float[]{sum, bMag};
    }

    // In place: the same kernels and structure as the heap methods above, with the stored vector passed by address.
    // Single pairs call the native single-pair kernels (today's for little-endian vectors, their _be forms for
    // big-endian ones). Bulk scoring goes pair by pair for short vectors on AVX-512, otherwise two stored targets per
    // downcall (_x2 or _x2_be), with an odd last target scored singly. Targets of 0 or less are skipped, so a pair is
    // the next two stored ones. As above, keep each segment (MemorySegment.ofArray, MemorySegment.ofAddress) inside
    // the call expression.

    @Override
    public float squareDistance(VectorFloat<?> a, int aoffset, long b, ByteOrder bOrder, int length) {
        return bOrder == ByteOrder.BIG_ENDIAN
                ? NativeSimdOps.euclidean_f32_be(MemorySegment.ofArray(((MemorySegmentVectorFloat) a).array()), aoffset,
                                                 MemorySegment.ofAddress(b), 0, length)
                : NativeSimdOps.euclidean_f32(MemorySegment.ofArray(((MemorySegmentVectorFloat) a).array()), aoffset,
                                              MemorySegment.ofAddress(b), 0, length);
    }

    @Override
    public float cosine(VectorFloat<?> a, int aoffset, long b, ByteOrder bOrder, int length) {
        return bOrder == ByteOrder.BIG_ENDIAN
                ? NativeSimdOps.cosine_f32_be(MemorySegment.ofArray(((MemorySegmentVectorFloat) a).array()), aoffset,
                                              MemorySegment.ofAddress(b), 0, length)
                : NativeSimdOps.cosine_f32(MemorySegment.ofArray(((MemorySegmentVectorFloat) a).array()), aoffset,
                                           MemorySegment.ofAddress(b), 0, length);
    }

    @Override
    public float squareDistance(long a, long b, ByteOrder order, int length) {
        // Two stored vectors: little-endian ones go to the plain kernel at their addresses.
        return order == ByteOrder.BIG_ENDIAN
                ? NativeSimdOps.euclidean_f32_be_be(MemorySegment.ofAddress(a), 0, MemorySegment.ofAddress(b), 0, length)
                : NativeSimdOps.euclidean_f32(MemorySegment.ofAddress(a), 0, MemorySegment.ofAddress(b), 0, length);
    }

    @Override
    public float cosine(long a, long b, ByteOrder order, int length) {
        // Two stored vectors: little-endian ones go to the plain kernel at their addresses.
        return order == ByteOrder.BIG_ENDIAN
                ? NativeSimdOps.cosine_f32_be_be(MemorySegment.ofAddress(a), 0, MemorySegment.ofAddress(b), 0, length)
                : NativeSimdOps.cosine_f32(MemorySegment.ofAddress(a), 0, MemorySegment.ofAddress(b), 0, length);
    }

    @Override
    public float dotProduct(long a, long b, ByteOrder order, int length) {
        // Two stored vectors: little-endian ones go to the plain kernel at their addresses.
        return order == ByteOrder.BIG_ENDIAN
                ? NativeSimdOps.dot_product_f32_be_be(MemorySegment.ofAddress(a), 0, MemorySegment.ofAddress(b), 0, length)
                : NativeSimdOps.dot_product_f32(MemorySegment.ofAddress(a), 0, MemorySegment.ofAddress(b), 0, length);
    }

    @Override
    public float dotProduct(VectorFloat<?> a, int aoffset, long b, ByteOrder bOrder, int length) {
        return bOrder == ByteOrder.BIG_ENDIAN
                ? NativeSimdOps.dot_product_f32_be(MemorySegment.ofArray(((MemorySegmentVectorFloat) a).array()), aoffset,
                                                   MemorySegment.ofAddress(b), 0, length)
                : NativeSimdOps.dot_product_f32(MemorySegment.ofArray(((MemorySegmentVectorFloat) a).array()), aoffset,
                                                MemorySegment.ofAddress(b), 0, length);
    }

    @Override
    public void dotProduct(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
        float[] qa = array(q);
        if (singlePair(qa.length)) {
            for (int i = 0; i < count; i++) {
                if (targets[i] > 0) results[i] = dotProduct(q, targets[i], targetOrder);
            }
            return;
        }
        boolean bigEndian = targetOrder == ByteOrder.BIG_ENDIAN;
        int first = -1;
        for (int i = 0; i < count; i++) {
            if (targets[i] <= 0) continue;
            if (first < 0) {
                first = i;
                continue;
            }
            unpack(bigEndian
                    ? NativeSimdOps.dot_product_f32_x2_be(MemorySegment.ofArray(qa), MemorySegment.ofAddress(targets[first]),
                            MemorySegment.ofAddress(targets[i]), qa.length)
                    : NativeSimdOps.dot_product_f32_x2(MemorySegment.ofArray(qa), MemorySegment.ofAddress(targets[first]),
                            MemorySegment.ofAddress(targets[i]), qa.length), results, first, i);
            first = -1;
        }
        if (first >= 0) {
            results[first] = dotProduct(q, targets[first], targetOrder);
        }
    }

    @Override
    public void cosine(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
        float[] qa = array(q);
        if (singlePair(qa.length)) {
            for (int i = 0; i < count; i++) {
                if (targets[i] > 0) results[i] = cosine(q, targets[i], targetOrder);
            }
            return;
        }
        boolean bigEndian = targetOrder == ByteOrder.BIG_ENDIAN;
        int first = -1;
        for (int i = 0; i < count; i++) {
            if (targets[i] <= 0) continue;
            if (first < 0) {
                first = i;
                continue;
            }
            unpack(bigEndian
                    ? NativeSimdOps.cosine_f32_x2_be(MemorySegment.ofArray(qa), MemorySegment.ofAddress(targets[first]),
                            MemorySegment.ofAddress(targets[i]), qa.length)
                    : NativeSimdOps.cosine_f32_x2(MemorySegment.ofArray(qa), MemorySegment.ofAddress(targets[first]),
                            MemorySegment.ofAddress(targets[i]), qa.length), results, first, i);
            first = -1;
        }
        if (first >= 0) {
            results[first] = cosine(q, targets[first], targetOrder);
        }
    }

    @Override
    public void squareDistance(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
        float[] qa = array(q);
        if (singlePair(qa.length)) {
            for (int i = 0; i < count; i++) {
                if (targets[i] > 0) results[i] = squareDistance(q, targets[i], targetOrder);
            }
            return;
        }
        boolean bigEndian = targetOrder == ByteOrder.BIG_ENDIAN;
        int first = -1;
        for (int i = 0; i < count; i++) {
            if (targets[i] <= 0) continue;
            if (first < 0) {
                first = i;
                continue;
            }
            unpack(bigEndian
                    ? NativeSimdOps.euclidean_f32_x2_be(MemorySegment.ofArray(qa), MemorySegment.ofAddress(targets[first]),
                            MemorySegment.ofAddress(targets[i]), qa.length)
                    : NativeSimdOps.euclidean_f32_x2(MemorySegment.ofArray(qa), MemorySegment.ofAddress(targets[first]),
                            MemorySegment.ofAddress(targets[i]), qa.length), results, first, i);
            first = -1;
        }
        if (first >= 0) {
            results[first] = squareDistance(q, targets[first], targetOrder);
        }
    }

    /** As {@link #unpack(long, float[], int)}, for two targets that need not be adjacent. */
    private static void unpack(long packed, float[] results, int first, int second) {
        results[first] = Float.intBitsToFloat((int) packed);
        results[second] = Float.intBitsToFloat((int) (packed >>> 32));
    }
}
