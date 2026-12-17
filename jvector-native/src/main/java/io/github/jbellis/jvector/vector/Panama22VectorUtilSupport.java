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

import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.FloatArray;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/**
 * The Panama support on JDK 22 and later, where off-heap memory is final: PQ decoding for diversity scoring writes into
 * 64-byte-aligned off-heap rows, so the row comparisons' vector loads never split cache lines (heap arrays are aligned
 * only by chance). Uses no native code; {@link NativeVectorUtilSupport} extends it.
 */
class Panama22VectorUtilSupport extends PanamaVectorUtilSupport {
    private static final VectorSpecies<Float> DO_S256 = FloatVector.SPECIES_256, DO_S128 = FloatVector.SPECIES_128,
            // At most 512 bits: a row comparison step loads four vectors, and rows are padded to 64 floats.
            DO_SP = FloatVector.SPECIES_PREFERRED.vectorBitSize() > 512 ? FloatVector.SPECIES_512 : FloatVector.SPECIES_PREFERRED;
    // Every vector value states its exact class, so stores keep their intrinsic in every JVM.
    private static final Class<?> DO_C256 = DO_S256.vectorType(), DO_C128 = DO_S128.vectorType(), DO_CP = DO_SP.vectorType();
    private static final ByteOrder DO_LE = ByteOrder.LITTLE_ENDIAN;
    // Codes that are not heap byte arrays are copied here first (a code is one byte per subspace).
    private static final ThreadLocal<byte[]> CODE = ThreadLocal.withInitial(() -> new byte[256]);

    /** PanamaVectorizationProvider creates this reflectively, from the same package, on JDK 22 and later. */
    Panama22VectorUtilSupport() {}

    // Scoring vectors in place reads native memory through a segment spanning all of it, a restricted operation, so it
    // is offered only when native access is enabled; otherwise callers keep the copy path and see no warning.
    private static final boolean IN_PLACE = Panama22VectorUtilSupport.class.getModule().isNativeAccessEnabled();

    @Override
    public boolean supportsInPlaceScoring() {
        return IN_PLACE;
    }

    // Each in-place method picks the kernel copy for the byte order once, at the top; see PanamaInPlaceKernels.

    @Override
    public float dotProduct(VectorFloat<?> a, int aoffset, long b, ByteOrder bOrder, int length) {
        if (!IN_PLACE) throw inPlaceUnavailable();
        return bOrder == ByteOrder.BIG_ENDIAN ? PanamaInPlaceKernels.dotProductBE(a, aoffset, b, 0, length)
                : PanamaInPlaceKernels.dotProductLE(a, aoffset, b, 0, length);
    }

    @Override
    public float cosine(VectorFloat<?> a, int aoffset, long b, ByteOrder bOrder, int length) {
        if (!IN_PLACE) throw inPlaceUnavailable();
        return bOrder == ByteOrder.BIG_ENDIAN ? PanamaInPlaceKernels.cosineBE(a, aoffset, b, 0, length)
                : PanamaInPlaceKernels.cosineLE(a, aoffset, b, 0, length);
    }

    @Override
    public float squareDistance(VectorFloat<?> a, int aoffset, long b, ByteOrder bOrder, int length) {
        if (!IN_PLACE) throw inPlaceUnavailable();
        return bOrder == ByteOrder.BIG_ENDIAN ? PanamaInPlaceKernels.squareDistanceBE(a, aoffset, b, 0, length)
                : PanamaInPlaceKernels.squareDistanceLE(a, aoffset, b, 0, length);
    }

    @Override
    public float dotProduct(long a, long b, ByteOrder order, int length) {
        if (!IN_PLACE) throw inPlaceUnavailable();
        return order == ByteOrder.BIG_ENDIAN ? PanamaInPlaceKernels.dotProductStoredBE(a, 0, b, 0, length)
                : PanamaInPlaceKernels.dotProductStoredLE(a, 0, b, 0, length);
    }

    @Override
    public float cosine(long a, long b, ByteOrder order, int length) {
        if (!IN_PLACE) throw inPlaceUnavailable();
        return order == ByteOrder.BIG_ENDIAN ? PanamaInPlaceKernels.cosineStoredBE(a, 0, b, 0, length)
                : PanamaInPlaceKernels.cosineStoredLE(a, 0, b, 0, length);
    }

    @Override
    public float squareDistance(long a, long b, ByteOrder order, int length) {
        if (!IN_PLACE) throw inPlaceUnavailable();
        return order == ByteOrder.BIG_ENDIAN ? PanamaInPlaceKernels.squareDistanceStoredBE(a, 0, b, 0, length)
                : PanamaInPlaceKernels.squareDistanceStoredLE(a, 0, b, 0, length);
    }

    @Override
    public void dotProduct(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
        if (!IN_PLACE) throw inPlaceUnavailable();
        if (targetOrder == ByteOrder.BIG_ENDIAN) PanamaInPlaceKernels.dotProductBE(q, targets, count, results);
        else PanamaInPlaceKernels.dotProductLE(q, targets, count, results);
    }

    @Override
    public void cosine(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
        if (!IN_PLACE) throw inPlaceUnavailable();
        if (targetOrder == ByteOrder.BIG_ENDIAN) PanamaInPlaceKernels.cosineBE(q, targets, count, results);
        else PanamaInPlaceKernels.cosineLE(q, targets, count, results);
    }

    @Override
    public void squareDistance(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
        if (!IN_PLACE) throw inPlaceUnavailable();
        if (targetOrder == ByteOrder.BIG_ENDIAN) PanamaInPlaceKernels.squareDistanceBE(q, targets, count, results);
        else PanamaInPlaceKernels.squareDistanceLE(q, targets, count, results);
    }

    private static UnsupportedOperationException inPlaceUnavailable() {
        return new UnsupportedOperationException("Scoring vectors in place needs native access: pass "
                + "--enable-native-access=ALL-UNNAMED (or the jvector module name)");
    }

    @Override
    public Object pqDecodeScratch(int floats) {
        return Arena.ofAuto().allocate(4L * floats, 64);
    }

    @Override
    public float pqDecode(VectorFloat<?> codebooks, int clusterCount, int width, int subspaces,
                          ByteSequence<?> code, int codeOffset, Object scratch, int offset) {
        float[] cb = ((FloatArray) codebooks).array();
        byte[] c = codeArray(code, codeOffset, subspaces);
        int co = c == code.get() ? code.offset() + codeOffset : 0;
        MemorySegment s = (MemorySegment) scratch;
        long dst = 4L * offset;
        if (width == 4) return decode4(cb, clusterCount, subspaces, c, co, s, dst);
        if (width != 6 && !DECODE_WIDE) return decodeNarrow(cb, clusterCount, width, subspaces, c, co, s, dst);
        if (width == 8) return decode8(cb, clusterCount, subspaces, c, co, s, dst);
        if (width == 12) return decode12(cb, clusterCount, subspaces, c, co, s, dst);
        return decode6(cb, clusterCount, subspaces, c, co, s, dst);
    }

    @Override
    public float pqDecodeAndCompare(VectorFloat<?> codebooks, int clusterCount, int width, int subspaces,
                                    ByteSequence<?> code, int codeOffset, Object scratch, int offset,
                                    int otherOffset, float[] result) {
        float[] cb = ((FloatArray) codebooks).array();
        byte[] c = codeArray(code, codeOffset, subspaces);
        int co = c == code.get() ? code.offset() + codeOffset : 0;
        MemorySegment s = (MemorySegment) scratch;
        long dst = 4L * offset, other = 4L * otherOffset;
        if (width == 4) return decodeDot4(cb, clusterCount, subspaces, c, co, s, dst, other, result);
        if (width != 6 && !DECODE_WIDE) return decodeDotNarrow(cb, clusterCount, width, subspaces, c, co, s, dst, other, result);
        if (width == 8) return decodeDot8(cb, clusterCount, subspaces, c, co, s, dst, other, result);
        if (width == 12) return decodeDot12(cb, clusterCount, subspaces, c, co, s, dst, other, result);
        return decodeDot6(cb, clusterCount, subspaces, c, co, s, dst, other, result);
    }

    @Override
    public float pqScratchDot(Object scratch, int offset1, int offset2, int length) {
        assert (length & 63) == 0 : length;
        return rowDot((MemorySegment) scratch, 4L * offset1, 4L * offset2, length);
    }

    @Override
    public void pqScratchClear(Object scratch, int offset, int length) {
        var s = (MemorySegment) scratch;
        for (long b = 4L * offset, end = b + 4L * length; b < end; b += 4) s.set(ValueLayout.JAVA_FLOAT, b, 0f);
    }

    @Override
    public float pqScratchSquareDistance(Object scratch, int offset1, int offset2, int length) {
        assert (length & 63) == 0 : length;
        return rowSquareDistance((MemorySegment) scratch, 4L * offset1, 4L * offset2, length);
    }

    /** The code's own array when it is one, else its bytes copied into a per-thread array from index 0. */
    private static byte[] codeArray(ByteSequence<?> code, int offset, int subspaces) {
        if (code.get() instanceof byte[]) return (byte[]) code.get();
        byte[] bytes = CODE.get();
        if (bytes.length < subspaces) CODE.set(bytes = new byte[subspaces]);
        MemorySegment.copy((MemorySegment) code.get(), ValueLayout.JAVA_BYTE, code.offset() + offset, bytes, 0, subspaces);
        return bytes;
    }

    private static float decode8(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst) {
        FloatVector n0 = (FloatVector) DO_C256.cast(FloatVector.zero(DO_S256)), n1 = n0;
        int i = 0, b = 0;
        for (; i + 2 <= m; i += 2, b += 2 * k * 8) {
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + Byte.toUnsignedInt(c[co + i]) * 8));
            x.intoMemorySegment(s, dst + 32L * i, DO_LE);
            n0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, n0));
            FloatVector y = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + k * 8 + Byte.toUnsignedInt(c[co + i + 1]) * 8));
            y.intoMemorySegment(s, dst + 32L * i + 32L, DO_LE);
            n1 = (FloatVector) DO_C256.cast(y.lanewise(VectorOperators.FMA, y, n1));
        }
        if (i < m) {
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + Byte.toUnsignedInt(c[co + i]) * 8));
            x.intoMemorySegment(s, dst + 32L * i, DO_LE);
            n0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, n0));
        }
        return n0.lanewise(VectorOperators.ADD, n1).reduceLanes(VectorOperators.ADD);
    }

    private static float decodeDot8(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst, long nb, float[] out) {
        FloatVector n0 = (FloatVector) DO_C256.cast(FloatVector.zero(DO_S256)), n1 = n0, d0 = n0, d1 = n0, q0 = n0, q1 = n0;
        int i = 0, b = 0;
        for (; i + 2 <= m; i += 2, b += 2 * k * 8) {
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + Byte.toUnsignedInt(c[co + i]) * 8));
            FloatVector u = (FloatVector) DO_C256.cast(FloatVector.fromMemorySegment(DO_S256, s, nb + 32L * i, DO_LE));
            x.intoMemorySegment(s, dst + 32L * i, DO_LE);
            FloatVector e = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.SUB, u));
            n0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, n0));
            d0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, u, d0));
            q0 = (FloatVector) DO_C256.cast(e.lanewise(VectorOperators.FMA, e, q0));
            FloatVector y = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + k * 8 + Byte.toUnsignedInt(c[co + i + 1]) * 8));
            FloatVector v = (FloatVector) DO_C256.cast(FloatVector.fromMemorySegment(DO_S256, s, nb + 32L * i + 32L, DO_LE));
            y.intoMemorySegment(s, dst + 32L * i + 32L, DO_LE);
            FloatVector f = (FloatVector) DO_C256.cast(y.lanewise(VectorOperators.SUB, v));
            n1 = (FloatVector) DO_C256.cast(y.lanewise(VectorOperators.FMA, y, n1));
            d1 = (FloatVector) DO_C256.cast(y.lanewise(VectorOperators.FMA, v, d1));
            q1 = (FloatVector) DO_C256.cast(f.lanewise(VectorOperators.FMA, f, q1));
        }
        if (i < m) {
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + Byte.toUnsignedInt(c[co + i]) * 8));
            FloatVector u = (FloatVector) DO_C256.cast(FloatVector.fromMemorySegment(DO_S256, s, nb + 32L * i, DO_LE));
            x.intoMemorySegment(s, dst + 32L * i, DO_LE);
            FloatVector e = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.SUB, u));
            n0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, n0));
            d0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, u, d0));
            q0 = (FloatVector) DO_C256.cast(e.lanewise(VectorOperators.FMA, e, q0));
        }
        out[0] = n0.lanewise(VectorOperators.ADD, n1).reduceLanes(VectorOperators.ADD);
        out[1] = q0.lanewise(VectorOperators.ADD, q1).reduceLanes(VectorOperators.ADD);
        return d0.lanewise(VectorOperators.ADD, d1).reduceLanes(VectorOperators.ADD);
    }

    private static float decode4(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst) {
        FloatVector n0 = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), n1 = n0;
        int i = 0, b = 0;
        for (; i + 2 <= m; i += 2, b += 2 * k * 4) {
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + Byte.toUnsignedInt(c[co + i]) * 4));
            x.intoMemorySegment(s, dst + 16L * i, DO_LE);
            n0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, n0));
            FloatVector y = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + k * 4 + Byte.toUnsignedInt(c[co + i + 1]) * 4));
            y.intoMemorySegment(s, dst + 16L * i + 16L, DO_LE);
            n1 = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, y, n1));
        }
        if (i < m) {
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + Byte.toUnsignedInt(c[co + i]) * 4));
            x.intoMemorySegment(s, dst + 16L * i, DO_LE);
            n0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, n0));
        }
        return n0.lanewise(VectorOperators.ADD, n1).reduceLanes(VectorOperators.ADD);
    }

    private static float decodeDot4(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst, long nb, float[] out) {
        FloatVector n0 = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), n1 = n0, d0 = n0, d1 = n0, q0 = n0, q1 = n0;
        int i = 0, b = 0;
        for (; i + 2 <= m; i += 2, b += 2 * k * 4) {
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + Byte.toUnsignedInt(c[co + i]) * 4));
            FloatVector u = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, nb + 16L * i, DO_LE));
            x.intoMemorySegment(s, dst + 16L * i, DO_LE);
            FloatVector e = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.SUB, u));
            n0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, n0));
            d0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, u, d0));
            q0 = (FloatVector) DO_C128.cast(e.lanewise(VectorOperators.FMA, e, q0));
            FloatVector y = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + k * 4 + Byte.toUnsignedInt(c[co + i + 1]) * 4));
            FloatVector v = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, nb + 16L * i + 16L, DO_LE));
            y.intoMemorySegment(s, dst + 16L * i + 16L, DO_LE);
            FloatVector f = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.SUB, v));
            n1 = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, y, n1));
            d1 = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, v, d1));
            q1 = (FloatVector) DO_C128.cast(f.lanewise(VectorOperators.FMA, f, q1));
        }
        if (i < m) {
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + Byte.toUnsignedInt(c[co + i]) * 4));
            FloatVector u = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, nb + 16L * i, DO_LE));
            x.intoMemorySegment(s, dst + 16L * i, DO_LE);
            FloatVector e = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.SUB, u));
            n0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, n0));
            d0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, u, d0));
            q0 = (FloatVector) DO_C128.cast(e.lanewise(VectorOperators.FMA, e, q0));
        }
        out[0] = n0.lanewise(VectorOperators.ADD, n1).reduceLanes(VectorOperators.ADD);
        out[1] = q0.lanewise(VectorOperators.ADD, q1).reduceLanes(VectorOperators.ADD);
        return d0.lanewise(VectorOperators.ADD, d1).reduceLanes(VectorOperators.ADD);
    }

    /** 8 or 12 floats per subspace in 128-bit parts, for hardware without 256-bit vectors (see DECODE_WIDE). */
    private static float decodeNarrow(float[] cb, int k, int w, int m, byte[] c, int co, MemorySegment s, long dst) {
        FloatVector n0 = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), n1 = n0, n2 = n0;
        boolean third = w == 12;
        for (int i = 0, b = 0; i < m; i++, b += k * w) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * w;
            long d = dst + 4L * w * i;
            FloatVector x0 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src));
            FloatVector x1 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 4));
            x0.intoMemorySegment(s, d, DO_LE);
            x1.intoMemorySegment(s, d + 16L, DO_LE);
            n0 = (FloatVector) DO_C128.cast(x0.lanewise(VectorOperators.FMA, x0, n0));
            n1 = (FloatVector) DO_C128.cast(x1.lanewise(VectorOperators.FMA, x1, n1));
            if (third) {
                FloatVector x2 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 8));
                x2.intoMemorySegment(s, d + 32L, DO_LE);
                n2 = (FloatVector) DO_C128.cast(x2.lanewise(VectorOperators.FMA, x2, n2));
            }
        }
        return n0.lanewise(VectorOperators.ADD, n1).lanewise(VectorOperators.ADD, n2).reduceLanes(VectorOperators.ADD);
    }

    private static float decodeDotNarrow(float[] cb, int k, int w, int m, byte[] c, int co, MemorySegment s, long dst, long nbo,
                                         float[] out) {
        FloatVector n0 = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), n1 = n0, n2 = n0;
        FloatVector d0 = n0, d1 = n0, d2 = n0, q0 = n0, q1 = n0, q2 = n0;
        boolean third = w == 12;
        for (int i = 0, b = 0; i < m; i++, b += k * w) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * w;
            long d = dst + 4L * w * i, o = nbo + 4L * w * i;
            FloatVector x0 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src));
            FloatVector x1 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 4));
            FloatVector u0 = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, o, DO_LE));
            FloatVector u1 = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, o + 16L, DO_LE));
            x0.intoMemorySegment(s, d, DO_LE);
            x1.intoMemorySegment(s, d + 16L, DO_LE);
            FloatVector e0 = (FloatVector) DO_C128.cast(x0.lanewise(VectorOperators.SUB, u0));
            FloatVector e1 = (FloatVector) DO_C128.cast(x1.lanewise(VectorOperators.SUB, u1));
            n0 = (FloatVector) DO_C128.cast(x0.lanewise(VectorOperators.FMA, x0, n0));
            n1 = (FloatVector) DO_C128.cast(x1.lanewise(VectorOperators.FMA, x1, n1));
            d0 = (FloatVector) DO_C128.cast(x0.lanewise(VectorOperators.FMA, u0, d0));
            d1 = (FloatVector) DO_C128.cast(x1.lanewise(VectorOperators.FMA, u1, d1));
            q0 = (FloatVector) DO_C128.cast(e0.lanewise(VectorOperators.FMA, e0, q0));
            q1 = (FloatVector) DO_C128.cast(e1.lanewise(VectorOperators.FMA, e1, q1));
            if (third) {
                FloatVector x2 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 8));
                FloatVector u2 = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, o + 32L, DO_LE));
                x2.intoMemorySegment(s, d + 32L, DO_LE);
                FloatVector e2 = (FloatVector) DO_C128.cast(x2.lanewise(VectorOperators.SUB, u2));
                n2 = (FloatVector) DO_C128.cast(x2.lanewise(VectorOperators.FMA, x2, n2));
                d2 = (FloatVector) DO_C128.cast(x2.lanewise(VectorOperators.FMA, u2, d2));
                q2 = (FloatVector) DO_C128.cast(e2.lanewise(VectorOperators.FMA, e2, q2));
            }
        }
        out[0] = n0.lanewise(VectorOperators.ADD, n1).lanewise(VectorOperators.ADD, n2).reduceLanes(VectorOperators.ADD);
        out[1] = q0.lanewise(VectorOperators.ADD, q1).lanewise(VectorOperators.ADD, q2).reduceLanes(VectorOperators.ADD);
        return d0.lanewise(VectorOperators.ADD, d1).lanewise(VectorOperators.ADD, d2).reduceLanes(VectorOperators.ADD);
    }

    private static float decode12(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst) {
        FloatVector na = (FloatVector) DO_C256.cast(FloatVector.zero(DO_S256));
        FloatVector nb = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128));
        for (int i = 0, b = 0; i < m; i++, b += k * 12) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * 12;
            long d = dst + 48L * i;
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, src));
            FloatVector y = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 8));
            x.intoMemorySegment(s, d, DO_LE);
            y.intoMemorySegment(s, d + 32L, DO_LE);
            na = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, na));
            nb = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, y, nb));
        }
        return na.reduceLanes(VectorOperators.ADD) + nb.reduceLanes(VectorOperators.ADD);
    }

    private static float decodeDot12(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst, long nbo, float[] out) {
        FloatVector na = (FloatVector) DO_C256.cast(FloatVector.zero(DO_S256)), da = na, qa = na;
        FloatVector nb = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), db = nb, qb = nb;
        for (int i = 0, b = 0; i < m; i++, b += k * 12) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * 12;
            long d = dst + 48L * i, o = nbo + 48L * i;
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, src));
            FloatVector y = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 8));
            FloatVector u = (FloatVector) DO_C256.cast(FloatVector.fromMemorySegment(DO_S256, s, o, DO_LE));
            FloatVector v = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, o + 32L, DO_LE));
            x.intoMemorySegment(s, d, DO_LE);
            y.intoMemorySegment(s, d + 32L, DO_LE);
            FloatVector e = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.SUB, u));
            FloatVector f = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.SUB, v));
            na = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, na));
            nb = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, y, nb));
            da = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, u, da));
            db = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, v, db));
            qa = (FloatVector) DO_C256.cast(e.lanewise(VectorOperators.FMA, e, qa));
            qb = (FloatVector) DO_C128.cast(f.lanewise(VectorOperators.FMA, f, qb));
        }
        out[0] = na.reduceLanes(VectorOperators.ADD) + nb.reduceLanes(VectorOperators.ADD);
        out[1] = qa.reduceLanes(VectorOperators.ADD) + qb.reduceLanes(VectorOperators.ADD);
        return da.reduceLanes(VectorOperators.ADD) + db.reduceLanes(VectorOperators.ADD);
    }

    private static float decode6(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst) {
        FloatVector na = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128));
        float ns = 0;
        for (int i = 0, b = 0; i < m; i++, b += k * 6) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * 6;
            long d = dst + 24L * i;
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src));
            x.intoMemorySegment(s, d, DO_LE);
            na = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, na));
            float e = cb[src + 4], f = cb[src + 5];
            s.set(ValueLayout.JAVA_FLOAT_UNALIGNED, d + 16L, e);
            s.set(ValueLayout.JAVA_FLOAT_UNALIGNED, d + 20L, f);
            ns += e * e + f * f;
        }
        return na.reduceLanes(VectorOperators.ADD) + ns;
    }

    private static float decodeDot6(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst, long nbo, float[] out) {
        FloatVector na = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), da = na, qa = na;
        float ns = 0, ds = 0, qs = 0;
        for (int i = 0, b = 0; i < m; i++, b += k * 6) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * 6;
            long d = dst + 24L * i, o = nbo + 24L * i;
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src));
            FloatVector u = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, o, DO_LE));
            x.intoMemorySegment(s, d, DO_LE);
            FloatVector g = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.SUB, u));
            na = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, na));
            da = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, u, da));
            qa = (FloatVector) DO_C128.cast(g.lanewise(VectorOperators.FMA, g, qa));
            float e = cb[src + 4], f = cb[src + 5];
            float ue = s.get(ValueLayout.JAVA_FLOAT_UNALIGNED, o + 16L), uf = s.get(ValueLayout.JAVA_FLOAT_UNALIGNED, o + 20L);
            s.set(ValueLayout.JAVA_FLOAT_UNALIGNED, d + 16L, e);
            s.set(ValueLayout.JAVA_FLOAT_UNALIGNED, d + 20L, f);
            ns += e * e + f * f;
            ds += e * ue + f * uf;
            qs += (e - ue) * (e - ue) + (f - uf) * (f - uf);
        }
        out[0] = na.reduceLanes(VectorOperators.ADD) + ns;
        out[1] = qa.reduceLanes(VectorOperators.ADD) + qs;
        return da.reduceLanes(VectorOperators.ADD) + ds;
    }

    private static float rowDot(MemorySegment s, long ao, long bo, int n) {
        FloatVector s0 = (FloatVector) DO_CP.cast(FloatVector.zero(DO_SP)), s1 = s0, s2 = s0, s3 = s0;
        long l = 4L * DO_SP.length();
        long end = 4L * n;
        for (long i = 0; i < end; i += 4 * l) {
            FloatVector a0 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i, DO_LE));
            FloatVector b0 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i, DO_LE));
            FloatVector a1 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 1 * l, DO_LE));
            FloatVector b1 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 1 * l, DO_LE));
            FloatVector a2 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 2 * l, DO_LE));
            FloatVector b2 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 2 * l, DO_LE));
            FloatVector a3 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 3 * l, DO_LE));
            FloatVector b3 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 3 * l, DO_LE));
            s0 = (FloatVector) DO_CP.cast(a0.lanewise(VectorOperators.FMA, b0, s0));
            s1 = (FloatVector) DO_CP.cast(a1.lanewise(VectorOperators.FMA, b1, s1));
            s2 = (FloatVector) DO_CP.cast(a2.lanewise(VectorOperators.FMA, b2, s2));
            s3 = (FloatVector) DO_CP.cast(a3.lanewise(VectorOperators.FMA, b3, s3));
        }
        return s0.lanewise(VectorOperators.ADD, s1).lanewise(VectorOperators.ADD, s2.lanewise(VectorOperators.ADD, s3)).reduceLanes(VectorOperators.ADD);
    }

    private static float rowSquareDistance(MemorySegment s, long ao, long bo, int n) {
        FloatVector s0 = (FloatVector) DO_CP.cast(FloatVector.zero(DO_SP)), s1 = s0, s2 = s0, s3 = s0;
        long l = 4L * DO_SP.length();
        long end = 4L * n;
        for (long i = 0; i < end; i += 4 * l) {
            FloatVector a0 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i, DO_LE));
            FloatVector b0 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i, DO_LE));
            FloatVector a1 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 1 * l, DO_LE));
            FloatVector b1 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 1 * l, DO_LE));
            FloatVector a2 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 2 * l, DO_LE));
            FloatVector b2 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 2 * l, DO_LE));
            FloatVector a3 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 3 * l, DO_LE));
            FloatVector b3 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 3 * l, DO_LE));
            FloatVector e0 = (FloatVector) DO_CP.cast(a0.lanewise(VectorOperators.SUB, b0));
            s0 = (FloatVector) DO_CP.cast(e0.lanewise(VectorOperators.FMA, e0, s0));
            FloatVector e1 = (FloatVector) DO_CP.cast(a1.lanewise(VectorOperators.SUB, b1));
            s1 = (FloatVector) DO_CP.cast(e1.lanewise(VectorOperators.FMA, e1, s1));
            FloatVector e2 = (FloatVector) DO_CP.cast(a2.lanewise(VectorOperators.SUB, b2));
            s2 = (FloatVector) DO_CP.cast(e2.lanewise(VectorOperators.FMA, e2, s2));
            FloatVector e3 = (FloatVector) DO_CP.cast(a3.lanewise(VectorOperators.SUB, b3));
            s3 = (FloatVector) DO_CP.cast(e3.lanewise(VectorOperators.FMA, e3, s3));
        }
        return s0.lanewise(VectorOperators.ADD, s1).lanewise(VectorOperators.ADD, s2.lanewise(VectorOperators.ADD, s3)).reduceLanes(VectorOperators.ADD);
    }

}
