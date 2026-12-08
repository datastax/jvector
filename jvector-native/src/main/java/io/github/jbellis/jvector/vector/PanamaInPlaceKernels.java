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

import io.github.jbellis.jvector.vector.types.FloatArray;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/**
 * The Panama float kernels with the second vector stored at a native address: copies of the kernels in
 * {@link PanamaVectorUtilSupport} (named in each Javadoc) in which only the stored operand's loads differ. They read
 * {@link #ALL}, one segment spanning all of memory, at the address plus the byte offset, in the byte order of the
 * copy: {@code LE} or {@code BE} in each name is a {@code static final} order, so each body loads with a constant
 * order and the Vector API reverses bytes in the load itself only where the order is not the platform's. Offsets
 * ({@code v2offset} and the like) count floats, as in the originals. Stored vectors need no alignment. The single
 * kernels also have {@code Stored} copies with the first vector stored too, for two vectors of one store.
 * <p>
 * {@link Panama22VectorUtilSupport} picks the copy for a call's byte order at the top of each call. Creating
 * {@link #ALL} is a restricted operation, so this class is used only when native access is enabled.
 */
final class PanamaInPlaceKernels {
    /** All of memory: the float stored at native address {@code a} is at offset {@code a}. */
    static final MemorySegment ALL = MemorySegment.NULL.reinterpret(Long.MAX_VALUE);
    private static final ByteOrder LE = ByteOrder.LITTLE_ENDIAN;
    private static final ByteOrder BE = ByteOrder.BIG_ENDIAN;
    private static final ValueLayout.OfFloat LE_FLOAT = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(LE);
    private static final ValueLayout.OfFloat BE_FLOAT = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(BE);
    /** The exact class of a preferred-width float vector, which the cosine kernels cast every vector to. */
    private static final Class<?> PREFERRED_FLOAT_CLASS = FloatVector.SPECIES_PREFERRED.vectorType();
    // As in PanamaVectorUtilSupport: whether a short dot product's leftover can fill a 128-bit vector.
    private static final boolean NARROW_TAILS =
            FloatVector.SPECIES_PREFERRED.length() > FloatVector.SPECIES_128.length();

    private PanamaInPlaceKernels() {}

    private static float[] arr(VectorFloat<?> v) {
        return ((FloatArray) v).array();
    }

    // ---- little-endian ----

    /** A copy of PanamaVectorUtilSupport.dotProduct(VectorFloat, int, VectorFloat, int, int), {@code v2} stored. */
    static float dotProductLE(VectorFloat<?> v1, int v1offset, long v2, int v2offset, final int length) {
        // Exactly one vector wide (the PQ subvector size on 128-bit hardware): handle it here.
        if (length == FloatVector.SPECIES_PREFERRED.length())
            return FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset)
                .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), LE)).reduceLanes(VectorOperators.ADD);

        //Common case first
        if (length >= 4 * FloatVector.SPECIES_PREFERRED.length())
            return dotProductPreferredLE(v1, v1offset, v2, v2offset, length);

        if (length > FloatVector.SPECIES_PREFERRED.length()) {
            // More than one and fewer than four preferred vectors. The first two vectors use separate sums, as in
            // dotProductPreferred, so their multiply-adds do not wait on each other.
            int vectorLength = FloatVector.SPECIES_PREFERRED.length();
            assert length > vectorLength && length < 4 * vectorLength : length;
            FloatVector sum0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
            int i = 0;
            if (length >= 2 * vectorLength) {
                FloatVector sum1 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset + vectorLength)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + vectorLength), LE), sum0);
                sum0 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), LE), sum0);
                sum0 = sum0.lanewise(VectorOperators.ADD, sum1);
                i = 2 * vectorLength;
            }
            if (length - i >= vectorLength) {
                sum0 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset + i)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), LE), sum0);
                i += vectorLength;
            }

            float resVec = sum0.reduceLanes(VectorOperators.ADD);
            // A partial vector of four or more floats (8 of 24 on AVX-512, say) runs on narrower vectors. Shorter ones
            // stay scalar: 64-bit float vectors are slower than scalar code on some CPUs, such as 128-bit ARM.
            if (NARROW_TAILS && length - i >= FloatVector.SPECIES_128.length())
                return resVec + dotProductLE(v1, v1offset + i, v2, v2offset + i, length - i);
            float resTail = 0;
            for (; i < length; i++)
                resTail += v1.get(v1offset + i) * ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
            return resVec + resTail;
        }

        // Fewer floats than one preferred vector, on the widest narrower shape that fits.
        if (length < FloatVector.SPECIES_128.length()) {
            if (length == FloatVector.SPECIES_64.length())
                return FloatVector.fromArray(FloatVector.SPECIES_64, arr(v1), v1offset)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset), LE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_64.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_64);
            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_64.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_64, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset + i), LE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += v1.get(v1offset + i) * ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        } else if (length < FloatVector.SPECIES_256.length()) {
            if (length == FloatVector.SPECIES_128.length())
                return FloatVector.fromArray(FloatVector.SPECIES_128, arr(v1), v1offset)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset), LE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_128.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_128);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_128.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_128, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset + i), LE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += v1.get(v1offset + i) * ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        } else {
            if (length == FloatVector.SPECIES_256.length())
                return FloatVector.fromArray(FloatVector.SPECIES_256, arr(v1), v1offset)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset), LE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_256.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_256);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_256.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_256, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset + i), LE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += v1.get(v1offset + i) * ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        }
    }

    /** A copy of PanamaVectorUtilSupport.dotProductPreferred, {@code vb} stored. */
    private static float dotProductPreferredLE(VectorFloat<?> va, int vaoffset, long vb, int vboffset, int length) {
        FloatVector sum0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
        FloatVector sum1 = sum0;
        FloatVector a0, a1, b0, b1;

        int vectorLength = FloatVector.SPECIES_PREFERRED.length();

        // Unrolled vector loop; for dot product from L1 cache, an unroll factor of 2 generally suffices.
        // If we are going to be getting data that's further down the hierarchy but not fetched off disk/network,
        // we might want to unroll further, e.g. to 8 (4 sets of a,b,sum with 3-ahead reads seems to work best).
        length -= vectorLength * 2;
        a0 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(va), vaoffset + vectorLength * 0);
        b0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 0), LE);
        a1 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(va), vaoffset + vectorLength * 1);
        b1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 1), LE);
        vaoffset += vectorLength * 2;
        vboffset += vectorLength * 2;
        while (length >= vectorLength * 2) {
            // All instructions in the main loop have no dependencies between them and can be executed in parallel.
            length -= vectorLength * 2;
            sum0 = a0.lanewise(VectorOperators.FMA, b0, sum0);
            a0 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(va), vaoffset + vectorLength * 0);
            b0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 0), LE);
            sum1 = a1.lanewise(VectorOperators.FMA, b1, sum1);
            a1 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(va), vaoffset + vectorLength * 1);
            b1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 1), LE);
            vaoffset += vectorLength * 2;
            vboffset += vectorLength * 2;
        }
        sum0 = a0.lanewise(VectorOperators.FMA, b0, sum0);
        sum1 = a1.lanewise(VectorOperators.FMA, b1, sum1);
        sum0 = sum0.lanewise(VectorOperators.ADD, sum1);

        // Process the remaining few vectors
        while (length >= vectorLength) {
            length -= vectorLength;
            FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(va), vaoffset);
            FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset), LE);
            vaoffset += vectorLength;
            vboffset += vectorLength;
            sum0 = a.lanewise(VectorOperators.FMA, b, sum0);
        }

        float resVec = sum0.reduceLanes(VectorOperators.ADD);
        float resTail = 0;

        // Process the tail
        for (; length > 0; --length)
            resTail += va.get(vaoffset++) * ALL.get(LE_FLOAT, vb + 4L * (vboffset++));

        return resVec + resTail;
    }

    /** A copy of PanamaVectorUtilSupport.cosine(VectorFloat, int, VectorFloat, int, int), {@code v2} stored. */
    static float cosineLE(VectorFloat<?> v1, int v1offset, long v2, int v2offset, int length) {
        // Every vector is cast to its class where held and used, as in PanamaVectorUtilSupport.cosine.
        var vsum = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        var vaMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        var vbMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
        for (int i = 0; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
            var a = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset + i));
            var b = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), LE));
            vsum = (FloatVector) PREFERRED_FLOAT_CLASS.cast(a.lanewise(VectorOperators.FMA, b, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vsum)));
            vaMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(a.lanewise(VectorOperators.FMA, a, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vaMagnitude)));
            vbMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(b.lanewise(VectorOperators.FMA, b, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vbMagnitude)));
        }

        float sum = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vsum)).reduceLanes(VectorOperators.ADD);
        float aMagnitude = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vaMagnitude)).reduceLanes(VectorOperators.ADD);
        float bMagnitude = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vbMagnitude)).reduceLanes(VectorOperators.ADD);

        for (int i = vectorizedLength; i < length; i++) {
            float b = ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
            sum += v1.get(v1offset + i) * b;
            aMagnitude += v1.get(v1offset + i) * v1.get(v1offset + i);
            bMagnitude += b * b;
        }

        return (float) (sum / Math.sqrt(aMagnitude * bMagnitude));
    }

    /** A copy of PanamaVectorUtilSupport.squareDistance(VectorFloat, int, VectorFloat, int, int), {@code v2} stored. */
    static float squareDistanceLE(VectorFloat<?> v1, int v1offset, long v2, int v2offset, final int length) {
        //Common case first
        if (length >= FloatVector.SPECIES_PREFERRED.length()) {
            if (length == FloatVector.SPECIES_PREFERRED.length())
                {
                var diff = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), LE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_PREFERRED);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), LE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = v1.get(v1offset + i) - ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        }

        if (length < FloatVector.SPECIES_128.length()) {
            if (length == FloatVector.SPECIES_64.length())
                {
                var diff = FloatVector.fromArray(FloatVector.SPECIES_64, arr(v1), v1offset)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset), LE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_64.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_64);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_64.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_64, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset + i), LE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = v1.get(v1offset + i) - ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        } else if (length < FloatVector.SPECIES_256.length()) {
            if (length == FloatVector.SPECIES_128.length())
                {
                var diff = FloatVector.fromArray(FloatVector.SPECIES_128, arr(v1), v1offset)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset), LE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_128.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_128);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_128.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_128, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset + i), LE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = v1.get(v1offset + i) - ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        } else {
            if (length == FloatVector.SPECIES_256.length())
                {
                var diff = FloatVector.fromArray(FloatVector.SPECIES_256, arr(v1), v1offset)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset), LE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_256.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_256);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_256.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_256, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset + i), LE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = v1.get(v1offset + i) - ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        }
    }

    /** A copy of PanamaVectorUtilSupport.dotProduct4, targets stored. */
    private static void dotProduct4LE(float[] q, long t0, long t1, long t2, long t3, int length, float[] results, int at) {
        int vectorLength = FloatVector.SPECIES_PREFERRED.length();
        var e0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
        var e1 = e0; var e2 = e0; var e3 = e0;
        var o0 = e0; var o1 = e0; var o2 = e0; var o3 = e0;
        int i = 0;
        for (; i + 2 * vectorLength <= length; i += 2 * vectorLength) {
            var a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, q, i);
            e0 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t0 + 4L * (i), LE), e0);
            e1 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t1 + 4L * (i), LE), e1);
            e2 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t2 + 4L * (i), LE), e2);
            e3 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t3 + 4L * (i), LE), e3);
            a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, q, i + vectorLength);
            o0 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t0 + 4L * (i + vectorLength), LE), o0);
            o1 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t1 + 4L * (i + vectorLength), LE), o1);
            o2 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t2 + 4L * (i + vectorLength), LE), o2);
            o3 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t3 + 4L * (i + vectorLength), LE), o3);
        }
        e0 = e0.lanewise(VectorOperators.ADD, o0); e1 = e1.lanewise(VectorOperators.ADD, o1); e2 = e2.lanewise(VectorOperators.ADD, o2); e3 = e3.lanewise(VectorOperators.ADD, o3);
        if (i + vectorLength <= length) {
            var a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, q, i);
            e0 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t0 + 4L * (i), LE), e0);
            e1 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t1 + 4L * (i), LE), e1);
            e2 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t2 + 4L * (i), LE), e2);
            e3 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t3 + 4L * (i), LE), e3);
            i += vectorLength;
        }
        float tail0 = 0, tail1 = 0, tail2 = 0, tail3 = 0;
        for (; i < length; i++) {
            float a = q[i];
            tail0 += a * ALL.get(LE_FLOAT, t0 + 4L * (i));
            tail1 += a * ALL.get(LE_FLOAT, t1 + 4L * (i));
            tail2 += a * ALL.get(LE_FLOAT, t2 + 4L * (i));
            tail3 += a * ALL.get(LE_FLOAT, t3 + 4L * (i));
        }
        results[at] = e0.reduceLanes(VectorOperators.ADD) + tail0;
        results[at + 1] = e1.reduceLanes(VectorOperators.ADD) + tail1;
        results[at + 2] = e2.reduceLanes(VectorOperators.ADD) + tail2;
        results[at + 3] = e3.reduceLanes(VectorOperators.ADD) + tail3;
    }

    /** A copy of PanamaVectorUtilSupport.squareDistance4, targets stored. */
    private static void squareDistance4LE(float[] q, long t0, long t1, long t2, long t3, int length, float[] results, int at) {
        var s0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
        var s1 = s0; var s2 = s0; var s3 = s0;
        int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
        int i = 0;
        for (; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
            var a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, q, i);
            var d0 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t0 + 4L * (i), LE));
            var d1 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t1 + 4L * (i), LE));
            var d2 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t2 + 4L * (i), LE));
            var d3 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t3 + 4L * (i), LE));
            s0 = d0.lanewise(VectorOperators.FMA, d0, s0);
            s1 = d1.lanewise(VectorOperators.FMA, d1, s1);
            s2 = d2.lanewise(VectorOperators.FMA, d2, s2);
            s3 = d3.lanewise(VectorOperators.FMA, d3, s3);
        }
        float r0 = s0.reduceLanes(VectorOperators.ADD);
        float r1 = s1.reduceLanes(VectorOperators.ADD);
        float r2 = s2.reduceLanes(VectorOperators.ADD);
        float r3 = s3.reduceLanes(VectorOperators.ADD);
        for (; i < length; i++) {
            float a = q[i];
            var d0 = a - ALL.get(LE_FLOAT, t0 + 4L * (i)); r0 += d0 * d0;
            var d1 = a - ALL.get(LE_FLOAT, t1 + 4L * (i)); r1 += d1 * d1;
            var d2 = a - ALL.get(LE_FLOAT, t2 + 4L * (i)); r2 += d2 * d2;
            var d3 = a - ALL.get(LE_FLOAT, t3 + 4L * (i)); r3 += d3 * d3;
        }
        results[at] = r0;
        results[at + 1] = r1;
        results[at + 2] = r2;
        results[at + 3] = r3;
    }

    /** A copy of PanamaVectorUtilSupport.cosine4, targets stored. */
    private static void cosine4LE(float[] q, long t0, long t1, long t2, long t3, int length, float[] results, int at) {
        var qq = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
        var s0 = qq; var s1 = qq; var s2 = qq; var s3 = qq;
        var n0 = qq; var n1 = qq; var n2 = qq; var n3 = qq;
        int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
        for (int i = 0; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
            var a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, q, i);
            var b0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t0 + 4L * (i), LE);
            var b1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t1 + 4L * (i), LE);
            var b2 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t2 + 4L * (i), LE);
            var b3 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t3 + 4L * (i), LE);
            qq = a.lanewise(VectorOperators.FMA, a, qq);
            s0 = a.lanewise(VectorOperators.FMA, b0, s0); n0 = b0.lanewise(VectorOperators.FMA, b0, n0);
            s1 = a.lanewise(VectorOperators.FMA, b1, s1); n1 = b1.lanewise(VectorOperators.FMA, b1, n1);
            s2 = a.lanewise(VectorOperators.FMA, b2, s2); n2 = b2.lanewise(VectorOperators.FMA, b2, n2);
            s3 = a.lanewise(VectorOperators.FMA, b3, s3); n3 = b3.lanewise(VectorOperators.FMA, b3, n3);
        }
        float aMagnitude = qq.reduceLanes(VectorOperators.ADD);
        float sum0 = s0.reduceLanes(VectorOperators.ADD), b0Magnitude = n0.reduceLanes(VectorOperators.ADD);
        float sum1 = s1.reduceLanes(VectorOperators.ADD), b1Magnitude = n1.reduceLanes(VectorOperators.ADD);
        float sum2 = s2.reduceLanes(VectorOperators.ADD), b2Magnitude = n2.reduceLanes(VectorOperators.ADD);
        float sum3 = s3.reduceLanes(VectorOperators.ADD), b3Magnitude = n3.reduceLanes(VectorOperators.ADD);
        for (int i = vectorizedLength; i < length; i++) {
            float a = q[i];
            aMagnitude += a * a;
            sum0 += a * ALL.get(LE_FLOAT, t0 + 4L * (i)); b0Magnitude += ALL.get(LE_FLOAT, t0 + 4L * (i)) * ALL.get(LE_FLOAT, t0 + 4L * (i));
            sum1 += a * ALL.get(LE_FLOAT, t1 + 4L * (i)); b1Magnitude += ALL.get(LE_FLOAT, t1 + 4L * (i)) * ALL.get(LE_FLOAT, t1 + 4L * (i));
            sum2 += a * ALL.get(LE_FLOAT, t2 + 4L * (i)); b2Magnitude += ALL.get(LE_FLOAT, t2 + 4L * (i)) * ALL.get(LE_FLOAT, t2 + 4L * (i));
            sum3 += a * ALL.get(LE_FLOAT, t3 + 4L * (i)); b3Magnitude += ALL.get(LE_FLOAT, t3 + 4L * (i)) * ALL.get(LE_FLOAT, t3 + 4L * (i));
        }
        results[at] = (float) (sum0 / Math.sqrt(aMagnitude * b0Magnitude));
        results[at + 1] = (float) (sum1 / Math.sqrt(aMagnitude * b1Magnitude));
        results[at + 2] = (float) (sum2 / Math.sqrt(aMagnitude * b2Magnitude));
        results[at + 3] = (float) (sum3 / Math.sqrt(aMagnitude * b3Magnitude));
    }

    /** PanamaVectorUtilSupport.dotProduct(VectorFloat, VectorFloat[], int, float[]), targets stored; 0 or less skipped. */
    static void dotProductLE(VectorFloat<?> q, long[] targets, int count, float[] results) {
        int i = 0;
        // shorter vectors take the other paths of dotProduct
        if (q.length() >= 2 * FloatVector.SPECIES_PREFERRED.length()) {
            for (; i + 4 <= count; i += 4) {
                if (targets[i] > 0 && targets[i + 1] > 0 && targets[i + 2] > 0 && targets[i + 3] > 0)
                    dotProduct4LE(arr(q), targets[i], targets[i + 1], targets[i + 2], targets[i + 3], q.length(), results, i);
                else
                    for (int j = i; j < i + 4; j++) if (targets[j] > 0) results[j] = dotProductLE(q, 0, targets[j], 0, q.length());
            }
        }
        for (; i < count; i++) {
            if (targets[i] > 0) results[i] = dotProductLE(q, 0, targets[i], 0, q.length());
        }
    }

    /** PanamaVectorUtilSupport.squareDistance(VectorFloat, VectorFloat[], int, float[]), targets stored; 0 or less skipped. */
    static void squareDistanceLE(VectorFloat<?> q, long[] targets, int count, float[] results) {
        int i = 0;
        // shorter vectors, and those exactly one vector wide, take the other paths of squareDistance
        if (q.length() > FloatVector.SPECIES_PREFERRED.length()) {
            for (; i + 4 <= count; i += 4) {
                if (targets[i] > 0 && targets[i + 1] > 0 && targets[i + 2] > 0 && targets[i + 3] > 0)
                    squareDistance4LE(arr(q), targets[i], targets[i + 1], targets[i + 2], targets[i + 3], q.length(), results, i);
                else
                    for (int j = i; j < i + 4; j++) if (targets[j] > 0) results[j] = squareDistanceLE(q, 0, targets[j], 0, q.length());
            }
        }
        for (; i < count; i++) {
            if (targets[i] > 0) results[i] = squareDistanceLE(q, 0, targets[i], 0, q.length());
        }
    }

    /** PanamaVectorUtilSupport.cosine(VectorFloat, VectorFloat[], int, float[]), targets stored; 0 or less skipped. */
    static void cosineLE(VectorFloat<?> q, long[] targets, int count, float[] results) {
        int i = 0;
        for (; i + 4 <= count; i += 4) {
            if (targets[i] > 0 && targets[i + 1] > 0 && targets[i + 2] > 0 && targets[i + 3] > 0)
                cosine4LE(arr(q), targets[i], targets[i + 1], targets[i + 2], targets[i + 3], q.length(), results, i);
            else
                for (int j = i; j < i + 4; j++) if (targets[j] > 0) results[j] = cosineLE(q, 0, targets[j], 0, q.length());
        }
        for (; i < count; i++) {
            if (targets[i] > 0) results[i] = cosineLE(q, 0, targets[i], 0, q.length());
        }
    }

    // ---- big-endian ----

    /** A copy of PanamaVectorUtilSupport.dotProduct(VectorFloat, int, VectorFloat, int, int), {@code v2} stored. */
    static float dotProductBE(VectorFloat<?> v1, int v1offset, long v2, int v2offset, final int length) {
        // Exactly one vector wide (the PQ subvector size on 128-bit hardware): handle it here.
        if (length == FloatVector.SPECIES_PREFERRED.length())
            return FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset)
                .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), BE)).reduceLanes(VectorOperators.ADD);

        //Common case first
        if (length >= 4 * FloatVector.SPECIES_PREFERRED.length())
            return dotProductPreferredBE(v1, v1offset, v2, v2offset, length);

        if (length > FloatVector.SPECIES_PREFERRED.length()) {
            // More than one and fewer than four preferred vectors. The first two vectors use separate sums, as in
            // dotProductPreferred, so their multiply-adds do not wait on each other.
            int vectorLength = FloatVector.SPECIES_PREFERRED.length();
            assert length > vectorLength && length < 4 * vectorLength : length;
            FloatVector sum0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
            int i = 0;
            if (length >= 2 * vectorLength) {
                FloatVector sum1 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset + vectorLength)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + vectorLength), BE), sum0);
                sum0 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), BE), sum0);
                sum0 = sum0.lanewise(VectorOperators.ADD, sum1);
                i = 2 * vectorLength;
            }
            if (length - i >= vectorLength) {
                sum0 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset + i)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), BE), sum0);
                i += vectorLength;
            }

            float resVec = sum0.reduceLanes(VectorOperators.ADD);
            // A partial vector of four or more floats (8 of 24 on AVX-512, say) runs on narrower vectors. Shorter ones
            // stay scalar: 64-bit float vectors are slower than scalar code on some CPUs, such as 128-bit ARM.
            if (NARROW_TAILS && length - i >= FloatVector.SPECIES_128.length())
                return resVec + dotProductBE(v1, v1offset + i, v2, v2offset + i, length - i);
            float resTail = 0;
            for (; i < length; i++)
                resTail += v1.get(v1offset + i) * ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
            return resVec + resTail;
        }

        // Fewer floats than one preferred vector, on the widest narrower shape that fits.
        if (length < FloatVector.SPECIES_128.length()) {
            if (length == FloatVector.SPECIES_64.length())
                return FloatVector.fromArray(FloatVector.SPECIES_64, arr(v1), v1offset)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset), BE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_64.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_64);
            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_64.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_64, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset + i), BE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += v1.get(v1offset + i) * ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        } else if (length < FloatVector.SPECIES_256.length()) {
            if (length == FloatVector.SPECIES_128.length())
                return FloatVector.fromArray(FloatVector.SPECIES_128, arr(v1), v1offset)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset), BE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_128.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_128);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_128.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_128, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset + i), BE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += v1.get(v1offset + i) * ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        } else {
            if (length == FloatVector.SPECIES_256.length())
                return FloatVector.fromArray(FloatVector.SPECIES_256, arr(v1), v1offset)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset), BE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_256.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_256);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_256.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_256, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset + i), BE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += v1.get(v1offset + i) * ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        }
    }

    /** A copy of PanamaVectorUtilSupport.dotProductPreferred, {@code vb} stored. */
    private static float dotProductPreferredBE(VectorFloat<?> va, int vaoffset, long vb, int vboffset, int length) {
        FloatVector sum0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
        FloatVector sum1 = sum0;
        FloatVector a0, a1, b0, b1;

        int vectorLength = FloatVector.SPECIES_PREFERRED.length();

        // Unrolled vector loop; for dot product from L1 cache, an unroll factor of 2 generally suffices.
        // If we are going to be getting data that's further down the hierarchy but not fetched off disk/network,
        // we might want to unroll further, e.g. to 8 (4 sets of a,b,sum with 3-ahead reads seems to work best).
        length -= vectorLength * 2;
        a0 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(va), vaoffset + vectorLength * 0);
        b0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 0), BE);
        a1 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(va), vaoffset + vectorLength * 1);
        b1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 1), BE);
        vaoffset += vectorLength * 2;
        vboffset += vectorLength * 2;
        while (length >= vectorLength * 2) {
            // All instructions in the main loop have no dependencies between them and can be executed in parallel.
            length -= vectorLength * 2;
            sum0 = a0.lanewise(VectorOperators.FMA, b0, sum0);
            a0 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(va), vaoffset + vectorLength * 0);
            b0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 0), BE);
            sum1 = a1.lanewise(VectorOperators.FMA, b1, sum1);
            a1 = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(va), vaoffset + vectorLength * 1);
            b1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 1), BE);
            vaoffset += vectorLength * 2;
            vboffset += vectorLength * 2;
        }
        sum0 = a0.lanewise(VectorOperators.FMA, b0, sum0);
        sum1 = a1.lanewise(VectorOperators.FMA, b1, sum1);
        sum0 = sum0.lanewise(VectorOperators.ADD, sum1);

        // Process the remaining few vectors
        while (length >= vectorLength) {
            length -= vectorLength;
            FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(va), vaoffset);
            FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset), BE);
            vaoffset += vectorLength;
            vboffset += vectorLength;
            sum0 = a.lanewise(VectorOperators.FMA, b, sum0);
        }

        float resVec = sum0.reduceLanes(VectorOperators.ADD);
        float resTail = 0;

        // Process the tail
        for (; length > 0; --length)
            resTail += va.get(vaoffset++) * ALL.get(BE_FLOAT, vb + 4L * (vboffset++));

        return resVec + resTail;
    }

    /** A copy of PanamaVectorUtilSupport.cosine(VectorFloat, int, VectorFloat, int, int), {@code v2} stored. */
    static float cosineBE(VectorFloat<?> v1, int v1offset, long v2, int v2offset, int length) {
        // Every vector is cast to its class where held and used, as in PanamaVectorUtilSupport.cosine.
        var vsum = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        var vaMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        var vbMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
        for (int i = 0; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
            var a = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset + i));
            var b = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), BE));
            vsum = (FloatVector) PREFERRED_FLOAT_CLASS.cast(a.lanewise(VectorOperators.FMA, b, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vsum)));
            vaMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(a.lanewise(VectorOperators.FMA, a, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vaMagnitude)));
            vbMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(b.lanewise(VectorOperators.FMA, b, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vbMagnitude)));
        }

        float sum = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vsum)).reduceLanes(VectorOperators.ADD);
        float aMagnitude = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vaMagnitude)).reduceLanes(VectorOperators.ADD);
        float bMagnitude = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vbMagnitude)).reduceLanes(VectorOperators.ADD);

        for (int i = vectorizedLength; i < length; i++) {
            float b = ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
            sum += v1.get(v1offset + i) * b;
            aMagnitude += v1.get(v1offset + i) * v1.get(v1offset + i);
            bMagnitude += b * b;
        }

        return (float) (sum / Math.sqrt(aMagnitude * bMagnitude));
    }

    /** A copy of PanamaVectorUtilSupport.squareDistance(VectorFloat, int, VectorFloat, int, int), {@code v2} stored. */
    static float squareDistanceBE(VectorFloat<?> v1, int v1offset, long v2, int v2offset, final int length) {
        //Common case first
        if (length >= FloatVector.SPECIES_PREFERRED.length()) {
            if (length == FloatVector.SPECIES_PREFERRED.length())
                {
                var diff = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), BE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_PREFERRED);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), BE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = v1.get(v1offset + i) - ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        }

        if (length < FloatVector.SPECIES_128.length()) {
            if (length == FloatVector.SPECIES_64.length())
                {
                var diff = FloatVector.fromArray(FloatVector.SPECIES_64, arr(v1), v1offset)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset), BE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_64.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_64);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_64.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_64, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset + i), BE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = v1.get(v1offset + i) - ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        } else if (length < FloatVector.SPECIES_256.length()) {
            if (length == FloatVector.SPECIES_128.length())
                {
                var diff = FloatVector.fromArray(FloatVector.SPECIES_128, arr(v1), v1offset)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset), BE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_128.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_128);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_128.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_128, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset + i), BE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = v1.get(v1offset + i) - ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        } else {
            if (length == FloatVector.SPECIES_256.length())
                {
                var diff = FloatVector.fromArray(FloatVector.SPECIES_256, arr(v1), v1offset)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset), BE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_256.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_256);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_256.length()) {
                FloatVector a = FloatVector.fromArray(FloatVector.SPECIES_256, arr(v1), v1offset + i);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset + i), BE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = v1.get(v1offset + i) - ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        }
    }

    /** A copy of PanamaVectorUtilSupport.dotProduct4, targets stored. */
    private static void dotProduct4BE(float[] q, long t0, long t1, long t2, long t3, int length, float[] results, int at) {
        int vectorLength = FloatVector.SPECIES_PREFERRED.length();
        var e0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
        var e1 = e0; var e2 = e0; var e3 = e0;
        var o0 = e0; var o1 = e0; var o2 = e0; var o3 = e0;
        int i = 0;
        for (; i + 2 * vectorLength <= length; i += 2 * vectorLength) {
            var a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, q, i);
            e0 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t0 + 4L * (i), BE), e0);
            e1 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t1 + 4L * (i), BE), e1);
            e2 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t2 + 4L * (i), BE), e2);
            e3 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t3 + 4L * (i), BE), e3);
            a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, q, i + vectorLength);
            o0 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t0 + 4L * (i + vectorLength), BE), o0);
            o1 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t1 + 4L * (i + vectorLength), BE), o1);
            o2 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t2 + 4L * (i + vectorLength), BE), o2);
            o3 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t3 + 4L * (i + vectorLength), BE), o3);
        }
        e0 = e0.lanewise(VectorOperators.ADD, o0); e1 = e1.lanewise(VectorOperators.ADD, o1); e2 = e2.lanewise(VectorOperators.ADD, o2); e3 = e3.lanewise(VectorOperators.ADD, o3);
        if (i + vectorLength <= length) {
            var a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, q, i);
            e0 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t0 + 4L * (i), BE), e0);
            e1 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t1 + 4L * (i), BE), e1);
            e2 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t2 + 4L * (i), BE), e2);
            e3 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t3 + 4L * (i), BE), e3);
            i += vectorLength;
        }
        float tail0 = 0, tail1 = 0, tail2 = 0, tail3 = 0;
        for (; i < length; i++) {
            float a = q[i];
            tail0 += a * ALL.get(BE_FLOAT, t0 + 4L * (i));
            tail1 += a * ALL.get(BE_FLOAT, t1 + 4L * (i));
            tail2 += a * ALL.get(BE_FLOAT, t2 + 4L * (i));
            tail3 += a * ALL.get(BE_FLOAT, t3 + 4L * (i));
        }
        results[at] = e0.reduceLanes(VectorOperators.ADD) + tail0;
        results[at + 1] = e1.reduceLanes(VectorOperators.ADD) + tail1;
        results[at + 2] = e2.reduceLanes(VectorOperators.ADD) + tail2;
        results[at + 3] = e3.reduceLanes(VectorOperators.ADD) + tail3;
    }

    /** A copy of PanamaVectorUtilSupport.squareDistance4, targets stored. */
    private static void squareDistance4BE(float[] q, long t0, long t1, long t2, long t3, int length, float[] results, int at) {
        var s0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
        var s1 = s0; var s2 = s0; var s3 = s0;
        int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
        int i = 0;
        for (; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
            var a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, q, i);
            var d0 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t0 + 4L * (i), BE));
            var d1 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t1 + 4L * (i), BE));
            var d2 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t2 + 4L * (i), BE));
            var d3 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t3 + 4L * (i), BE));
            s0 = d0.lanewise(VectorOperators.FMA, d0, s0);
            s1 = d1.lanewise(VectorOperators.FMA, d1, s1);
            s2 = d2.lanewise(VectorOperators.FMA, d2, s2);
            s3 = d3.lanewise(VectorOperators.FMA, d3, s3);
        }
        float r0 = s0.reduceLanes(VectorOperators.ADD);
        float r1 = s1.reduceLanes(VectorOperators.ADD);
        float r2 = s2.reduceLanes(VectorOperators.ADD);
        float r3 = s3.reduceLanes(VectorOperators.ADD);
        for (; i < length; i++) {
            float a = q[i];
            var d0 = a - ALL.get(BE_FLOAT, t0 + 4L * (i)); r0 += d0 * d0;
            var d1 = a - ALL.get(BE_FLOAT, t1 + 4L * (i)); r1 += d1 * d1;
            var d2 = a - ALL.get(BE_FLOAT, t2 + 4L * (i)); r2 += d2 * d2;
            var d3 = a - ALL.get(BE_FLOAT, t3 + 4L * (i)); r3 += d3 * d3;
        }
        results[at] = r0;
        results[at + 1] = r1;
        results[at + 2] = r2;
        results[at + 3] = r3;
    }

    /** A copy of PanamaVectorUtilSupport.cosine4, targets stored. */
    private static void cosine4BE(float[] q, long t0, long t1, long t2, long t3, int length, float[] results, int at) {
        var qq = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
        var s0 = qq; var s1 = qq; var s2 = qq; var s3 = qq;
        var n0 = qq; var n1 = qq; var n2 = qq; var n3 = qq;
        int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
        for (int i = 0; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
            var a = FloatVector.fromArray(FloatVector.SPECIES_PREFERRED, q, i);
            var b0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t0 + 4L * (i), BE);
            var b1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t1 + 4L * (i), BE);
            var b2 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t2 + 4L * (i), BE);
            var b3 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, t3 + 4L * (i), BE);
            qq = a.lanewise(VectorOperators.FMA, a, qq);
            s0 = a.lanewise(VectorOperators.FMA, b0, s0); n0 = b0.lanewise(VectorOperators.FMA, b0, n0);
            s1 = a.lanewise(VectorOperators.FMA, b1, s1); n1 = b1.lanewise(VectorOperators.FMA, b1, n1);
            s2 = a.lanewise(VectorOperators.FMA, b2, s2); n2 = b2.lanewise(VectorOperators.FMA, b2, n2);
            s3 = a.lanewise(VectorOperators.FMA, b3, s3); n3 = b3.lanewise(VectorOperators.FMA, b3, n3);
        }
        float aMagnitude = qq.reduceLanes(VectorOperators.ADD);
        float sum0 = s0.reduceLanes(VectorOperators.ADD), b0Magnitude = n0.reduceLanes(VectorOperators.ADD);
        float sum1 = s1.reduceLanes(VectorOperators.ADD), b1Magnitude = n1.reduceLanes(VectorOperators.ADD);
        float sum2 = s2.reduceLanes(VectorOperators.ADD), b2Magnitude = n2.reduceLanes(VectorOperators.ADD);
        float sum3 = s3.reduceLanes(VectorOperators.ADD), b3Magnitude = n3.reduceLanes(VectorOperators.ADD);
        for (int i = vectorizedLength; i < length; i++) {
            float a = q[i];
            aMagnitude += a * a;
            sum0 += a * ALL.get(BE_FLOAT, t0 + 4L * (i)); b0Magnitude += ALL.get(BE_FLOAT, t0 + 4L * (i)) * ALL.get(BE_FLOAT, t0 + 4L * (i));
            sum1 += a * ALL.get(BE_FLOAT, t1 + 4L * (i)); b1Magnitude += ALL.get(BE_FLOAT, t1 + 4L * (i)) * ALL.get(BE_FLOAT, t1 + 4L * (i));
            sum2 += a * ALL.get(BE_FLOAT, t2 + 4L * (i)); b2Magnitude += ALL.get(BE_FLOAT, t2 + 4L * (i)) * ALL.get(BE_FLOAT, t2 + 4L * (i));
            sum3 += a * ALL.get(BE_FLOAT, t3 + 4L * (i)); b3Magnitude += ALL.get(BE_FLOAT, t3 + 4L * (i)) * ALL.get(BE_FLOAT, t3 + 4L * (i));
        }
        results[at] = (float) (sum0 / Math.sqrt(aMagnitude * b0Magnitude));
        results[at + 1] = (float) (sum1 / Math.sqrt(aMagnitude * b1Magnitude));
        results[at + 2] = (float) (sum2 / Math.sqrt(aMagnitude * b2Magnitude));
        results[at + 3] = (float) (sum3 / Math.sqrt(aMagnitude * b3Magnitude));
    }

    /** PanamaVectorUtilSupport.dotProduct(VectorFloat, VectorFloat[], int, float[]), targets stored; 0 or less skipped. */
    static void dotProductBE(VectorFloat<?> q, long[] targets, int count, float[] results) {
        int i = 0;
        // shorter vectors take the other paths of dotProduct
        if (q.length() >= 2 * FloatVector.SPECIES_PREFERRED.length()) {
            for (; i + 4 <= count; i += 4) {
                if (targets[i] > 0 && targets[i + 1] > 0 && targets[i + 2] > 0 && targets[i + 3] > 0)
                    dotProduct4BE(arr(q), targets[i], targets[i + 1], targets[i + 2], targets[i + 3], q.length(), results, i);
                else
                    for (int j = i; j < i + 4; j++) if (targets[j] > 0) results[j] = dotProductBE(q, 0, targets[j], 0, q.length());
            }
        }
        for (; i < count; i++) {
            if (targets[i] > 0) results[i] = dotProductBE(q, 0, targets[i], 0, q.length());
        }
    }

    /** PanamaVectorUtilSupport.squareDistance(VectorFloat, VectorFloat[], int, float[]), targets stored; 0 or less skipped. */
    static void squareDistanceBE(VectorFloat<?> q, long[] targets, int count, float[] results) {
        int i = 0;
        // shorter vectors, and those exactly one vector wide, take the other paths of squareDistance
        if (q.length() > FloatVector.SPECIES_PREFERRED.length()) {
            for (; i + 4 <= count; i += 4) {
                if (targets[i] > 0 && targets[i + 1] > 0 && targets[i + 2] > 0 && targets[i + 3] > 0)
                    squareDistance4BE(arr(q), targets[i], targets[i + 1], targets[i + 2], targets[i + 3], q.length(), results, i);
                else
                    for (int j = i; j < i + 4; j++) if (targets[j] > 0) results[j] = squareDistanceBE(q, 0, targets[j], 0, q.length());
            }
        }
        for (; i < count; i++) {
            if (targets[i] > 0) results[i] = squareDistanceBE(q, 0, targets[i], 0, q.length());
        }
    }

    /** PanamaVectorUtilSupport.cosine(VectorFloat, VectorFloat[], int, float[]), targets stored; 0 or less skipped. */
    static void cosineBE(VectorFloat<?> q, long[] targets, int count, float[] results) {
        int i = 0;
        for (; i + 4 <= count; i += 4) {
            if (targets[i] > 0 && targets[i + 1] > 0 && targets[i + 2] > 0 && targets[i + 3] > 0)
                cosine4BE(arr(q), targets[i], targets[i + 1], targets[i + 2], targets[i + 3], q.length(), results, i);
            else
                for (int j = i; j < i + 4; j++) if (targets[j] > 0) results[j] = cosineBE(q, 0, targets[j], 0, q.length());
        }
        for (; i < count; i++) {
            if (targets[i] > 0) results[i] = cosineBE(q, 0, targets[i], 0, q.length());
        }
    }

    // ---- both vectors stored, little-endian ----
    // The kernels above with the first vector stored too, as for two vectors of one store: only its loads differ.

    /** A copy of PanamaVectorUtilSupport.dotProduct(VectorFloat, int, VectorFloat, int, int), {@code v1} and {@code v2} stored. */
    static float dotProductStoredLE(long v1, int v1offset, long v2, int v2offset, final int length) {
        // Exactly one vector wide (the PQ subvector size on 128-bit hardware): handle it here.
        if (length == FloatVector.SPECIES_PREFERRED.length())
            return FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset), LE)
                .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), LE)).reduceLanes(VectorOperators.ADD);

        //Common case first
        if (length >= 4 * FloatVector.SPECIES_PREFERRED.length())
            return dotProductPreferredStoredLE(v1, v1offset, v2, v2offset, length);

        if (length > FloatVector.SPECIES_PREFERRED.length()) {
            // More than one and fewer than four preferred vectors. The first two vectors use separate sums, as in
            // dotProductPreferred, so their multiply-adds do not wait on each other.
            int vectorLength = FloatVector.SPECIES_PREFERRED.length();
            assert length > vectorLength && length < 4 * vectorLength : length;
            FloatVector sum0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
            int i = 0;
            if (length >= 2 * vectorLength) {
                FloatVector sum1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset + vectorLength), LE)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + vectorLength), LE), sum0);
                sum0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset), LE)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), LE), sum0);
                sum0 = sum0.lanewise(VectorOperators.ADD, sum1);
                i = 2 * vectorLength;
            }
            if (length - i >= vectorLength) {
                sum0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset + i), LE)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), LE), sum0);
                i += vectorLength;
            }

            float resVec = sum0.reduceLanes(VectorOperators.ADD);
            // A partial vector of four or more floats (8 of 24 on AVX-512, say) runs on narrower vectors. Shorter ones
            // stay scalar: 64-bit float vectors are slower than scalar code on some CPUs, such as 128-bit ARM.
            if (NARROW_TAILS && length - i >= FloatVector.SPECIES_128.length())
                return resVec + dotProductStoredLE(v1, v1offset + i, v2, v2offset + i, length - i);
            float resTail = 0;
            for (; i < length; i++)
                resTail += ALL.get(LE_FLOAT, v1 + 4L * (v1offset + i)) * ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
            return resVec + resTail;
        }

        // Fewer floats than one preferred vector, on the widest narrower shape that fits.
        if (length < FloatVector.SPECIES_128.length()) {
            if (length == FloatVector.SPECIES_64.length())
                return FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v1 + 4L * (v1offset), LE)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset), LE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_64.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_64);
            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_64.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v1 + 4L * (v1offset + i), LE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset + i), LE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += ALL.get(LE_FLOAT, v1 + 4L * (v1offset + i)) * ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        } else if (length < FloatVector.SPECIES_256.length()) {
            if (length == FloatVector.SPECIES_128.length())
                return FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v1 + 4L * (v1offset), LE)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset), LE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_128.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_128);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_128.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v1 + 4L * (v1offset + i), LE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset + i), LE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += ALL.get(LE_FLOAT, v1 + 4L * (v1offset + i)) * ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        } else {
            if (length == FloatVector.SPECIES_256.length())
                return FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v1 + 4L * (v1offset), LE)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset), LE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_256.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_256);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_256.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v1 + 4L * (v1offset + i), LE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset + i), LE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += ALL.get(LE_FLOAT, v1 + 4L * (v1offset + i)) * ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        }
    }

    /** A copy of PanamaVectorUtilSupport.dotProductPreferred, {@code vb} stored. */
    private static float dotProductPreferredStoredLE(long va, int vaoffset, long vb, int vboffset, int length) {
        FloatVector sum0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
        FloatVector sum1 = sum0;
        FloatVector a0, a1, b0, b1;

        int vectorLength = FloatVector.SPECIES_PREFERRED.length();

        // Unrolled vector loop; for dot product from L1 cache, an unroll factor of 2 generally suffices.
        // If we are going to be getting data that's further down the hierarchy but not fetched off disk/network,
        // we might want to unroll further, e.g. to 8 (4 sets of a,b,sum with 3-ahead reads seems to work best).
        length -= vectorLength * 2;
        a0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, va + 4L * (vaoffset + vectorLength * 0), LE);
        b0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 0), LE);
        a1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, va + 4L * (vaoffset + vectorLength * 1), LE);
        b1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 1), LE);
        vaoffset += vectorLength * 2;
        vboffset += vectorLength * 2;
        while (length >= vectorLength * 2) {
            // All instructions in the main loop have no dependencies between them and can be executed in parallel.
            length -= vectorLength * 2;
            sum0 = a0.lanewise(VectorOperators.FMA, b0, sum0);
            a0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, va + 4L * (vaoffset + vectorLength * 0), LE);
            b0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 0), LE);
            sum1 = a1.lanewise(VectorOperators.FMA, b1, sum1);
            a1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, va + 4L * (vaoffset + vectorLength * 1), LE);
            b1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 1), LE);
            vaoffset += vectorLength * 2;
            vboffset += vectorLength * 2;
        }
        sum0 = a0.lanewise(VectorOperators.FMA, b0, sum0);
        sum1 = a1.lanewise(VectorOperators.FMA, b1, sum1);
        sum0 = sum0.lanewise(VectorOperators.ADD, sum1);

        // Process the remaining few vectors
        while (length >= vectorLength) {
            length -= vectorLength;
            FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, va + 4L * (vaoffset), LE);
            FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset), LE);
            vaoffset += vectorLength;
            vboffset += vectorLength;
            sum0 = a.lanewise(VectorOperators.FMA, b, sum0);
        }

        float resVec = sum0.reduceLanes(VectorOperators.ADD);
        float resTail = 0;

        // Process the tail
        for (; length > 0; --length)
            resTail += ALL.get(LE_FLOAT, va + 4L * (vaoffset++)) * ALL.get(LE_FLOAT, vb + 4L * (vboffset++));

        return resVec + resTail;
    }

    /** A copy of PanamaVectorUtilSupport.cosine(VectorFloat, int, VectorFloat, int, int), {@code v1} and {@code v2} stored. */
    static float cosineStoredLE(long v1, int v1offset, long v2, int v2offset, int length) {
        // Every vector is cast to its class where held and used, as in PanamaVectorUtilSupport.cosine.
        var vsum = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        var vaMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        var vbMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
        for (int i = 0; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
            var a = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset + i), LE));
            var b = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), LE));
            vsum = (FloatVector) PREFERRED_FLOAT_CLASS.cast(a.lanewise(VectorOperators.FMA, b, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vsum)));
            vaMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(a.lanewise(VectorOperators.FMA, a, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vaMagnitude)));
            vbMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(b.lanewise(VectorOperators.FMA, b, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vbMagnitude)));
        }

        float sum = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vsum)).reduceLanes(VectorOperators.ADD);
        float aMagnitude = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vaMagnitude)).reduceLanes(VectorOperators.ADD);
        float bMagnitude = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vbMagnitude)).reduceLanes(VectorOperators.ADD);

        for (int i = vectorizedLength; i < length; i++) {
            float b = ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
            sum += ALL.get(LE_FLOAT, v1 + 4L * (v1offset + i)) * b;
            aMagnitude += ALL.get(LE_FLOAT, v1 + 4L * (v1offset + i)) * ALL.get(LE_FLOAT, v1 + 4L * (v1offset + i));
            bMagnitude += b * b;
        }

        return (float) (sum / Math.sqrt(aMagnitude * bMagnitude));
    }

    /** A copy of PanamaVectorUtilSupport.squareDistance(VectorFloat, int, VectorFloat, int, int), {@code v1} and {@code v2} stored. */
    static float squareDistanceStoredLE(long v1, int v1offset, long v2, int v2offset, final int length) {
        //Common case first
        if (length >= FloatVector.SPECIES_PREFERRED.length()) {
            if (length == FloatVector.SPECIES_PREFERRED.length())
                {
                var diff = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset), LE)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), LE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_PREFERRED);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset + i), LE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), LE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = ALL.get(LE_FLOAT, v1 + 4L * (v1offset + i)) - ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        }

        if (length < FloatVector.SPECIES_128.length()) {
            if (length == FloatVector.SPECIES_64.length())
                {
                var diff = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v1 + 4L * (v1offset), LE)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset), LE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_64.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_64);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_64.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v1 + 4L * (v1offset + i), LE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset + i), LE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = ALL.get(LE_FLOAT, v1 + 4L * (v1offset + i)) - ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        } else if (length < FloatVector.SPECIES_256.length()) {
            if (length == FloatVector.SPECIES_128.length())
                {
                var diff = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v1 + 4L * (v1offset), LE)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset), LE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_128.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_128);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_128.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v1 + 4L * (v1offset + i), LE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset + i), LE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = ALL.get(LE_FLOAT, v1 + 4L * (v1offset + i)) - ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        } else {
            if (length == FloatVector.SPECIES_256.length())
                {
                var diff = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v1 + 4L * (v1offset), LE)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset), LE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_256.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_256);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_256.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v1 + 4L * (v1offset + i), LE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset + i), LE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = ALL.get(LE_FLOAT, v1 + 4L * (v1offset + i)) - ALL.get(LE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        }
    }

    // ---- both vectors stored, big-endian ----
    // The kernels above with the first vector stored too, as for two vectors of one store: only its loads differ.

    /** A copy of PanamaVectorUtilSupport.dotProduct(VectorFloat, int, VectorFloat, int, int), {@code v1} and {@code v2} stored. */
    static float dotProductStoredBE(long v1, int v1offset, long v2, int v2offset, final int length) {
        // Exactly one vector wide (the PQ subvector size on 128-bit hardware): handle it here.
        if (length == FloatVector.SPECIES_PREFERRED.length())
            return FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset), BE)
                .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), BE)).reduceLanes(VectorOperators.ADD);

        //Common case first
        if (length >= 4 * FloatVector.SPECIES_PREFERRED.length())
            return dotProductPreferredStoredBE(v1, v1offset, v2, v2offset, length);

        if (length > FloatVector.SPECIES_PREFERRED.length()) {
            // More than one and fewer than four preferred vectors. The first two vectors use separate sums, as in
            // dotProductPreferred, so their multiply-adds do not wait on each other.
            int vectorLength = FloatVector.SPECIES_PREFERRED.length();
            assert length > vectorLength && length < 4 * vectorLength : length;
            FloatVector sum0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
            int i = 0;
            if (length >= 2 * vectorLength) {
                FloatVector sum1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset + vectorLength), BE)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + vectorLength), BE), sum0);
                sum0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset), BE)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), BE), sum0);
                sum0 = sum0.lanewise(VectorOperators.ADD, sum1);
                i = 2 * vectorLength;
            }
            if (length - i >= vectorLength) {
                sum0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset + i), BE)
                        .lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), BE), sum0);
                i += vectorLength;
            }

            float resVec = sum0.reduceLanes(VectorOperators.ADD);
            // A partial vector of four or more floats (8 of 24 on AVX-512, say) runs on narrower vectors. Shorter ones
            // stay scalar: 64-bit float vectors are slower than scalar code on some CPUs, such as 128-bit ARM.
            if (NARROW_TAILS && length - i >= FloatVector.SPECIES_128.length())
                return resVec + dotProductStoredBE(v1, v1offset + i, v2, v2offset + i, length - i);
            float resTail = 0;
            for (; i < length; i++)
                resTail += ALL.get(BE_FLOAT, v1 + 4L * (v1offset + i)) * ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
            return resVec + resTail;
        }

        // Fewer floats than one preferred vector, on the widest narrower shape that fits.
        if (length < FloatVector.SPECIES_128.length()) {
            if (length == FloatVector.SPECIES_64.length())
                return FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v1 + 4L * (v1offset), BE)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset), BE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_64.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_64);
            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_64.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v1 + 4L * (v1offset + i), BE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset + i), BE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += ALL.get(BE_FLOAT, v1 + 4L * (v1offset + i)) * ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        } else if (length < FloatVector.SPECIES_256.length()) {
            if (length == FloatVector.SPECIES_128.length())
                return FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v1 + 4L * (v1offset), BE)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset), BE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_128.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_128);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_128.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v1 + 4L * (v1offset + i), BE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset + i), BE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += ALL.get(BE_FLOAT, v1 + 4L * (v1offset + i)) * ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        } else {
            if (length == FloatVector.SPECIES_256.length())
                return FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v1 + 4L * (v1offset), BE)
                    .lanewise(VectorOperators.MUL, FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset), BE)).reduceLanes(VectorOperators.ADD);

            final int vectorizedLength = FloatVector.SPECIES_256.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_256);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_256.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v1 + 4L * (v1offset + i), BE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset + i), BE);
                sum = a.lanewise(VectorOperators.FMA, b, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i)
                res += ALL.get(BE_FLOAT, v1 + 4L * (v1offset + i)) * ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));

            return res;
        }
    }

    /** A copy of PanamaVectorUtilSupport.dotProductPreferred, {@code vb} stored. */
    private static float dotProductPreferredStoredBE(long va, int vaoffset, long vb, int vboffset, int length) {
        FloatVector sum0 = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
        FloatVector sum1 = sum0;
        FloatVector a0, a1, b0, b1;

        int vectorLength = FloatVector.SPECIES_PREFERRED.length();

        // Unrolled vector loop; for dot product from L1 cache, an unroll factor of 2 generally suffices.
        // If we are going to be getting data that's further down the hierarchy but not fetched off disk/network,
        // we might want to unroll further, e.g. to 8 (4 sets of a,b,sum with 3-ahead reads seems to work best).
        length -= vectorLength * 2;
        a0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, va + 4L * (vaoffset + vectorLength * 0), BE);
        b0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 0), BE);
        a1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, va + 4L * (vaoffset + vectorLength * 1), BE);
        b1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 1), BE);
        vaoffset += vectorLength * 2;
        vboffset += vectorLength * 2;
        while (length >= vectorLength * 2) {
            // All instructions in the main loop have no dependencies between them and can be executed in parallel.
            length -= vectorLength * 2;
            sum0 = a0.lanewise(VectorOperators.FMA, b0, sum0);
            a0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, va + 4L * (vaoffset + vectorLength * 0), BE);
            b0 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 0), BE);
            sum1 = a1.lanewise(VectorOperators.FMA, b1, sum1);
            a1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, va + 4L * (vaoffset + vectorLength * 1), BE);
            b1 = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset + vectorLength * 1), BE);
            vaoffset += vectorLength * 2;
            vboffset += vectorLength * 2;
        }
        sum0 = a0.lanewise(VectorOperators.FMA, b0, sum0);
        sum1 = a1.lanewise(VectorOperators.FMA, b1, sum1);
        sum0 = sum0.lanewise(VectorOperators.ADD, sum1);

        // Process the remaining few vectors
        while (length >= vectorLength) {
            length -= vectorLength;
            FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, va + 4L * (vaoffset), BE);
            FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, vb + 4L * (vboffset), BE);
            vaoffset += vectorLength;
            vboffset += vectorLength;
            sum0 = a.lanewise(VectorOperators.FMA, b, sum0);
        }

        float resVec = sum0.reduceLanes(VectorOperators.ADD);
        float resTail = 0;

        // Process the tail
        for (; length > 0; --length)
            resTail += ALL.get(BE_FLOAT, va + 4L * (vaoffset++)) * ALL.get(BE_FLOAT, vb + 4L * (vboffset++));

        return resVec + resTail;
    }

    /** A copy of PanamaVectorUtilSupport.cosine(VectorFloat, int, VectorFloat, int, int), {@code v1} and {@code v2} stored. */
    static float cosineStoredBE(long v1, int v1offset, long v2, int v2offset, int length) {
        // Every vector is cast to its class where held and used, as in PanamaVectorUtilSupport.cosine.
        var vsum = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        var vaMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        var vbMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.zero(FloatVector.SPECIES_PREFERRED));
        int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
        for (int i = 0; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
            var a = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset + i), BE));
            var b = (FloatVector) PREFERRED_FLOAT_CLASS.cast(FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), BE));
            vsum = (FloatVector) PREFERRED_FLOAT_CLASS.cast(a.lanewise(VectorOperators.FMA, b, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vsum)));
            vaMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(a.lanewise(VectorOperators.FMA, a, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vaMagnitude)));
            vbMagnitude = (FloatVector) PREFERRED_FLOAT_CLASS.cast(b.lanewise(VectorOperators.FMA, b, (FloatVector) PREFERRED_FLOAT_CLASS.cast(vbMagnitude)));
        }

        float sum = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vsum)).reduceLanes(VectorOperators.ADD);
        float aMagnitude = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vaMagnitude)).reduceLanes(VectorOperators.ADD);
        float bMagnitude = ((FloatVector) PREFERRED_FLOAT_CLASS.cast(vbMagnitude)).reduceLanes(VectorOperators.ADD);

        for (int i = vectorizedLength; i < length; i++) {
            float b = ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
            sum += ALL.get(BE_FLOAT, v1 + 4L * (v1offset + i)) * b;
            aMagnitude += ALL.get(BE_FLOAT, v1 + 4L * (v1offset + i)) * ALL.get(BE_FLOAT, v1 + 4L * (v1offset + i));
            bMagnitude += b * b;
        }

        return (float) (sum / Math.sqrt(aMagnitude * bMagnitude));
    }

    /** A copy of PanamaVectorUtilSupport.squareDistance(VectorFloat, int, VectorFloat, int, int), {@code v1} and {@code v2} stored. */
    static float squareDistanceStoredBE(long v1, int v1offset, long v2, int v2offset, final int length) {
        //Common case first
        if (length >= FloatVector.SPECIES_PREFERRED.length()) {
            if (length == FloatVector.SPECIES_PREFERRED.length())
                {
                var diff = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset), BE)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset), BE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_PREFERRED.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_PREFERRED);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_PREFERRED.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v1 + 4L * (v1offset + i), BE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_PREFERRED, ALL, v2 + 4L * (v2offset + i), BE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = ALL.get(BE_FLOAT, v1 + 4L * (v1offset + i)) - ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        }

        if (length < FloatVector.SPECIES_128.length()) {
            if (length == FloatVector.SPECIES_64.length())
                {
                var diff = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v1 + 4L * (v1offset), BE)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset), BE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_64.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_64);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_64.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v1 + 4L * (v1offset + i), BE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_64, ALL, v2 + 4L * (v2offset + i), BE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = ALL.get(BE_FLOAT, v1 + 4L * (v1offset + i)) - ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        } else if (length < FloatVector.SPECIES_256.length()) {
            if (length == FloatVector.SPECIES_128.length())
                {
                var diff = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v1 + 4L * (v1offset), BE)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset), BE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_128.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_128);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_128.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v1 + 4L * (v1offset + i), BE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_128, ALL, v2 + 4L * (v2offset + i), BE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = ALL.get(BE_FLOAT, v1 + 4L * (v1offset + i)) - ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        } else {
            if (length == FloatVector.SPECIES_256.length())
                {
                var diff = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v1 + 4L * (v1offset), BE)
                        .lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset), BE));
                return diff.lanewise(VectorOperators.MUL, diff).reduceLanes(VectorOperators.ADD);
            }

            final int vectorizedLength = FloatVector.SPECIES_256.loopBound(length);
            FloatVector sum = FloatVector.zero(FloatVector.SPECIES_256);

            int i = 0;
            // Process the vectorized part
            for (; i < vectorizedLength; i += FloatVector.SPECIES_256.length()) {
                FloatVector a = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v1 + 4L * (v1offset + i), BE);
                FloatVector b = FloatVector.fromMemorySegment(FloatVector.SPECIES_256, ALL, v2 + 4L * (v2offset + i), BE);
                var diff = a.lanewise(VectorOperators.SUB, b);
                sum = diff.lanewise(VectorOperators.FMA, diff, sum);
            }

            float res = sum.reduceLanes(VectorOperators.ADD);

            // Process the tail
            for (; i < length; ++i) {
                var diff = ALL.get(BE_FLOAT, v1 + 4L * (v1offset + i)) - ALL.get(BE_FLOAT, v2 + 4L * (v2offset + i));
                res += diff * diff;
            }

            return res;
        }
    }
}
