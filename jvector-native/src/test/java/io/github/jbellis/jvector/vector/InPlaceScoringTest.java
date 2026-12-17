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

import io.github.jbellis.jvector.vector.cnative.LibraryLoader;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.jupiter.api.Test;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The in-place forms of dotProduct, cosine and squareDistance, on every provider that has them (the Panama provider
 * on Java 22+, and the native one where its library loads): each equals the provider's heap kernel on a copy of the
 * stored floats, within a tolerance (lane order and FMA differ between kernels), for both byte orders, lengths that
 * reach every loop and tail, and addresses that are not float-aligned. The bulk forms equal the single ones and skip
 * targets of 0 or less. Two stored vectors score as their heap copies do.
 */
class InPlaceScoringTest {
    private static final ByteOrder[] ORDERS = {ByteOrder.LITTLE_ENDIAN, ByteOrder.BIG_ENDIAN};

    /** 1..70 reach every narrow path and tail; the rest are common embedding sizes. */
    private static int[] dimensions() {
        int[] dims = new int[70 + 6];
        for (int d = 1; d <= 70; d++) dims[d - 1] = d;
        System.arraycopy(new int[]{128, 384, 768, 1024, 1536, 3072}, 0, dims, 70, 6);
        return dims;
    }

    private static List<VectorUtilSupport> providers() {
        List<VectorUtilSupport> providers = new ArrayList<>();
        providers.add(new Panama22VectorUtilSupport());
        boolean nativeLoaded;
        try {
            nativeLoaded = LibraryLoader.loadJvector();
        } catch (Throwable unavailable) {
            nativeLoaded = false;
        }
        if (nativeLoaded) providers.add(NativeVectorUtilSupport.create());
        return providers;
    }

    private static VectorFloat<?> vector(float[] values) {
        return new MemorySegmentVectorFloat(values.clone());
    }

    private static float[] gaussian(Random random, int dim) {
        float[] v = new float[dim];
        for (int i = 0; i < dim; i++) v[i] = (float) random.nextGaussian();
        return v;
    }

    /** Writes {@code values} at byte {@code offset} of {@code segment} in {@code order}; returns their address. */
    private static long store(MemorySegment segment, long offset, float[] values, ByteOrder order) {
        var layout = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(order);
        for (int i = 0; i < values.length; i++) segment.set(layout, offset + 4L * i, values[i]);
        return segment.address() + offset;
    }

    /** Sum of |a_i b_i|: the scale of a dot product's rounding error. */
    private static double dotScale(float[] a, float[] b) {
        double s = 0;
        for (int i = 0; i < a.length; i++) s += Math.abs((double) a[i] * b[i]);
        return s;
    }

    private static double squareScale(float[] a, float[] b) {
        double s = 0;
        for (int i = 0; i < a.length; i++) s += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
        return s;
    }

    @Test
    void singleScoresEqualHeapScores() {
        Random random = new Random(1101);
        for (VectorUtilSupport p : providers()) {
            assertTrue(p.supportsInPlaceScoring(), p.getClass() + " should score in place with native access");
            for (int dim : dimensions()) {
                float[] qv = gaussian(random, dim), xv = gaussian(random, dim);
                VectorFloat<?> q = vector(qv), x = vector(xv);
                for (ByteOrder order : ORDERS) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment segment = arena.allocate(4L * dim + 8, 8);
                        for (int misalign = 0; misalign < 4; misalign++) {
                            long address = store(segment, misalign, xv, order);
                            String where = p.getClass().getSimpleName() + " dim=" + dim + " " + order + " +" + misalign;
                            double tolerance = 1e-6 * dim * dotScale(qv, xv) + 1e-30;
                            assertEquals(p.dotProduct(q, x), p.dotProduct(q, address, order), tolerance, "dot " + where);
                            assertEquals(p.dotProduct(q, 0, x, 0, dim), p.dotProduct(q, 0, address, order, dim), tolerance,
                                         "dot offset " + where);
                            assertEquals(p.cosine(q, x), p.cosine(q, address, order), 1e-5, "cosine " + where);
                            double squareTolerance = 1e-6 * dim * squareScale(qv, xv) + 1e-30;
                            assertEquals(p.squareDistance(q, x), p.squareDistance(q, address, order), squareTolerance,
                                         "squareDistance " + where);
                            assertEquals(p.squareDistance(q, 0, x, 0, dim), p.squareDistance(q, 0, address, order, dim),
                                         squareTolerance, "squareDistance offset " + where);
                        }
                    }
                }
            }
        }
    }

    /** Two stored vectors score as their heap copies do, both stored in each byte order and at unaligned addresses. */
    @Test
    void storedPairScoresEqualHeapScores() {
        Random random = new Random(1105);
        for (VectorUtilSupport p : providers()) {
            for (int dim : dimensions()) {
                float[] av = gaussian(random, dim), bv = gaussian(random, dim);
                VectorFloat<?> a = vector(av), b = vector(bv);
                for (ByteOrder order : ORDERS) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment segment = arena.allocate(8L * dim + 16, 8);
                        for (int misalign = 0; misalign < 4; misalign++) {
                            long first = store(segment, misalign, av, order);
                            long second = store(segment, 4L * dim + 8 + (3 - misalign), bv, order);
                            String where = p.getClass().getSimpleName() + " dim=" + dim + " " + order + " +" + misalign;
                            assertEquals(p.dotProduct(a, b), p.dotProduct(first, second, order, dim),
                                         1e-6 * dim * dotScale(av, bv) + 1e-30, "dot " + where);
                            assertEquals(p.cosine(a, b), p.cosine(first, second, order, dim), 1e-5, "cosine " + where);
                            assertEquals(p.squareDistance(a, b), p.squareDistance(first, second, order, dim),
                                         1e-6 * dim * squareScale(av, bv) + 1e-30, "squareDistance " + where);
                        }
                    }
                }
            }
        }
    }

    /** A query offset scores the query's slice, as the heap offset forms do. */
    @Test
    void queryOffsetScoresTheSlice() {
        Random random = new Random(1102);
        for (VectorUtilSupport p : providers()) {
            for (int dim : new int[]{3, 17, 100, 768}) {
                float[] qv = gaussian(random, dim + 5), xv = gaussian(random, dim);
                VectorFloat<?> q = vector(qv), x = vector(xv);
                float[] slice = Arrays.copyOfRange(qv, 5, 5 + dim);
                for (ByteOrder order : ORDERS) {
                    try (Arena arena = Arena.ofConfined()) {
                        long address = store(arena.allocate(4L * dim + 4), 1, xv, order);
                        double tolerance = 1e-6 * dim * dotScale(slice, xv) + 1e-30;
                        assertEquals(p.dotProduct(q, 5, x, 0, dim), p.dotProduct(q, 5, address, order, dim), tolerance);
                        assertEquals(p.cosine(q, 5, x, 0, dim), p.cosine(q, 5, address, order, dim), 1e-5);
                        assertEquals(p.squareDistance(q, 5, x, 0, dim), p.squareDistance(q, 5, address, order, dim),
                                     1e-6 * dim * squareScale(slice, xv) + 1e-30);
                    }
                }
            }
        }
    }

    /** Bulk results equal single ones, targets of 0 or less are skipped, and mixed groups score the rest. */
    @Test
    void bulkEqualsSingleAndSkipsUnstored() {
        Random random = new Random(1103);
        int count = 13;
        for (VectorUtilSupport p : providers()) {
            for (int dim : new int[]{1, 4, 7, 8, 15, 16, 17, 31, 33, 64, 100, 768, 1536}) {
                float[] qv = gaussian(random, dim);
                VectorFloat<?> q = vector(qv);
                for (ByteOrder order : ORDERS) {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment segment = arena.allocate((4L * dim + 4) * count);
                        float[][] xs = new float[count][];
                        long[] all = new long[count], mixed = new long[count];
                        for (int i = 0; i < count; i++) {
                            xs[i] = gaussian(random, dim);
                            all[i] = store(segment, (4L * dim + 4) * i + i % 4, xs[i], order);
                            // Groups of four with none, one and several unstored targets; 0 and negative both skip.
                            mixed[i] = i == 1 || i == 6 || i == 7 ? 0 : i == 11 ? -all[i] : all[i];
                        }
                        for (long[] targets : new long[][]{all, mixed}) {
                            float[] dot = new float[count], cos = new float[count], l2 = new float[count];
                            Arrays.fill(dot, -42f);
                            Arrays.fill(cos, -42f);
                            Arrays.fill(l2, -42f);
                            p.dotProduct(q, targets, order, count, dot);
                            p.cosine(q, targets, order, count, cos);
                            p.squareDistance(q, targets, order, count, l2);
                            for (int i = 0; i < count; i++) {
                                String where = p.getClass().getSimpleName() + " dim=" + dim + " " + order + " i=" + i;
                                if (targets[i] <= 0) {
                                    assertEquals(-42f, dot[i], "skipped dot " + where);
                                    assertEquals(-42f, cos[i], "skipped cosine " + where);
                                    assertEquals(-42f, l2[i], "skipped squareDistance " + where);
                                    continue;
                                }
                                assertEquals(p.dotProduct(q, targets[i], order), dot[i],
                                             1e-6 * dim * dotScale(qv, xs[i]) + 1e-30, "dot " + where);
                                assertEquals(p.cosine(q, targets[i], order), cos[i], 1e-5, "cosine " + where);
                                assertEquals(p.squareDistance(q, targets[i], order), l2[i],
                                             1e-6 * dim * squareScale(qv, xs[i]) + 1e-30, "squareDistance " + where);
                            }
                        }
                    }
                }
            }
        }
    }

    /** The similarity functions' in-place forms give their heap scores, through the process's provider. */
    @Test
    void similarityFunctionsScoreInPlace() {
        if (!VectorUtil.supportsInPlaceScoring()) return;
        Random random = new Random(1104);
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        for (int dim : new int[]{5, 100, 1024}) {
            float[] qv = gaussian(random, dim), xv = gaussian(random, dim);
            VectorFloat<?> q = vts.createFloatVector(qv), x = vts.createFloatVector(xv);
            for (ByteOrder order : ORDERS) {
                try (Arena arena = Arena.ofConfined()) {
                    long address = store(arena.allocate(4L * dim + 4), 3, xv, order);
                    for (VectorSimilarityFunction vsf : VectorSimilarityFunction.values()) {
                        float heap = vsf.compare(q, x);
                        assertEquals(heap, vsf.compare(q, address, order), 1e-5 * (1 + Math.abs(heap)), vsf + " " + order);
                        float[] results = {-42f, -42f};
                        vsf.compare(q, new long[]{address, 0}, order, 2, results);
                        assertEquals(heap, results[0], 1e-5 * (1 + Math.abs(heap)), vsf + " bulk " + order);
                        assertEquals(-42f, results[1], vsf + " bulk skipped " + order);
                    }
                }
            }
        }
        for (int dim : new int[]{5, 100, 1024}) {
            float[] av = gaussian(random, dim), bv = gaussian(random, dim);
            VectorFloat<?> a = vts.createFloatVector(av), b = vts.createFloatVector(bv);
            for (ByteOrder order : ORDERS) {
                try (Arena arena = Arena.ofConfined()) {
                    MemorySegment segment = arena.allocate(8L * dim + 8);
                    long first = store(segment, 1, av, order), second = store(segment, 4L * dim + 6, bv, order);
                    for (VectorSimilarityFunction vsf : VectorSimilarityFunction.values()) {
                        float heap = vsf.compare(a, b);
                        assertEquals(heap, vsf.compare(first, second, order, dim), 1e-5 * (1 + Math.abs(heap)),
                                     vsf + " stored pair " + order);
                    }
                }
            }
        }
        var q = vts.createFloatVector(4);
        assertThrows(IllegalArgumentException.class, () -> VectorUtil.dotProduct(q, 0L, ByteOrder.LITTLE_ENDIAN));
        assertThrows(IllegalArgumentException.class, () -> VectorUtil.dotProduct(0L, 64L, ByteOrder.LITTLE_ENDIAN, 4));
        assertThrows(IllegalArgumentException.class, () -> VectorUtil.cosine(64L, -8L, ByteOrder.BIG_ENDIAN, 4));
        assertThrows(IllegalArgumentException.class, () -> VectorUtil.squareL2Distance(q, -8L, ByteOrder.BIG_ENDIAN));
        assertThrows(IllegalArgumentException.class,
                     () -> VectorUtil.cosine(q, new long[2], ByteOrder.BIG_ENDIAN, 3, new float[3]));
    }

    /** The default provider scores nothing in place; callers keep the copy path. */
    @Test
    void defaultProviderHasNoInPlaceScoring() {
        var scalar = new DefaultVectorUtilSupport();
        assertFalse(scalar.supportsInPlaceScoring());
        var q = new ArrayVectorFloat(new float[4]);
        assertThrows(UnsupportedOperationException.class, () -> scalar.dotProduct(q, 64L, ByteOrder.LITTLE_ENDIAN));
        assertThrows(UnsupportedOperationException.class, () -> scalar.cosine(q, 64L, ByteOrder.BIG_ENDIAN));
        assertThrows(UnsupportedOperationException.class, () -> scalar.squareDistance(q, 64L, ByteOrder.BIG_ENDIAN));
        assertThrows(UnsupportedOperationException.class, () -> scalar.dotProduct(64L, 128L, ByteOrder.LITTLE_ENDIAN, 4));
        assertThrows(UnsupportedOperationException.class, () -> scalar.cosine(64L, 128L, ByteOrder.BIG_ENDIAN, 4));
        assertThrows(UnsupportedOperationException.class, () -> scalar.squareDistance(64L, 128L, ByteOrder.BIG_ENDIAN, 4));
    }
}
