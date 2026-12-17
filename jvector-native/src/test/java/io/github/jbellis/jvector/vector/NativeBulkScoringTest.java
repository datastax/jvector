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

import io.github.jbellis.jvector.vector.cnative.NativeSimdOps;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.jupiter.api.Test;

import java.lang.foreign.MemorySegment;
import java.util.Random;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The native bulk methods must return exactly the bits of the single-pair kernels, for every length (the fused loops,
 * their tails and the short capped paths) and every group size (pairs and an odd last target), whether they score two
 * targets per downcall or, for short vectors on AVX-512, one. Run under JVECTOR_MAX_ISA=avx2 / sse42 as well to cover
 * the narrower tiers.
 */
class NativeBulkScoringTest {
    private static final int[] LENGTHS = IntStream.concat(IntStream.rangeClosed(1, 80),
            IntStream.of(127, 128, 129, 255, 768, 1023, 1024, 1536, 3072)).toArray();
    private static final int[] COUNTS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 32};
    private static final float SENTINEL = Float.intBitsToFloat(0x7fc0beef);

    private interface Single { float score(VectorUtilSupport s, VectorFloat<?> a, VectorFloat<?> b); }
    private interface Bulk { void score(VectorUtilSupport s, VectorFloat<?> q, VectorFloat<?>[] t, int count, float[] out); }

    @Test
    void dotProductMatchesSinglePairBits() {
        check("dotProduct", VectorUtilSupport::dotProduct, VectorUtilSupport::dotProduct);
    }

    @Test
    void cosineMatchesSinglePairBits() {
        check("cosine", VectorUtilSupport::cosine, VectorUtilSupport::cosine);
    }

    @Test
    void squareDistanceMatchesSinglePairBits() {
        check("squareDistance", VectorUtilSupport::squareDistance, VectorUtilSupport::squareDistance);
    }

    private static void check(String name, Single single, Bulk bulk) {
        var provider = NativeTestSupport.requireNativeProvider();
        var support = provider.getVectorUtilSupport();
        var vts = provider.getVectorTypeSupport();
        var random = new Random(821);
        for (int length : LENGTHS) {
            for (int count : COUNTS) {
                var q = randomVector(vts, random, length);
                var targets = new VectorFloat<?>[count + 1];   // one spare slot: bulk must stop at count
                for (int i = 0; i < targets.length; i++) targets[i] = randomVector(vts, random, length);
                float[] out = new float[count + 3];
                java.util.Arrays.fill(out, SENTINEL);
                bulk.score(support, q, targets, count, out);
                for (int i = 0; i < count; i++) {
                    float want = single.score(support, q, targets[i]);
                    assertEquals(Float.floatToRawIntBits(want), Float.floatToRawIntBits(out[i]),
                            () -> name + " length " + length + " count " + count + ": bulk differs from single");
                }
                for (int i = count; i < out.length; i++) {
                    assertEquals(Float.floatToRawIntBits(SENTINEL), Float.floatToRawIntBits(out[i]),
                            name + " length " + length + " count " + count + ": wrote past count");
                }
            }
        }
    }

    /**
     * Calls the _x2 kernels directly, so that every length is covered on every ISA: on AVX-512 the bulk methods
     * keep single-pair calls for short vectors and would not reach these kernels there.
     */
    @Test
    void x2KernelsMatchSinglePairBits() {
        var provider = NativeTestSupport.requireNativeProvider();
        var support = provider.getVectorUtilSupport();
        var vts = provider.getVectorTypeSupport();
        var random = new Random(866);
        for (int length : LENGTHS) {
            var q = randomVector(vts, random, length);
            var t0 = randomVector(vts, random, length);
            var t1 = randomVector(vts, random, length);
            float[] qa = array(q), a0 = array(t0), a1 = array(t1);
            assertPair("dotProduct", length, support.dotProduct(q, t0), support.dotProduct(q, t1),
                    NativeSimdOps.dot_product_f32_x2(MemorySegment.ofArray(qa), MemorySegment.ofArray(a0), MemorySegment.ofArray(a1), length));
            assertPair("cosine", length, support.cosine(q, t0), support.cosine(q, t1),
                    NativeSimdOps.cosine_f32_x2(MemorySegment.ofArray(qa), MemorySegment.ofArray(a0), MemorySegment.ofArray(a1), length));
            assertPair("squareDistance", length, support.squareDistance(q, t0), support.squareDistance(q, t1),
                    NativeSimdOps.euclidean_f32_x2(MemorySegment.ofArray(qa), MemorySegment.ofArray(a0), MemorySegment.ofArray(a1), length));
        }
    }

    private static void assertPair(String name, int length, float want0, float want1, long packed) {
        assertEquals(Float.floatToRawIntBits(want0), (int) packed, () -> name + " length " + length + ": first target differs");
        assertEquals(Float.floatToRawIntBits(want1), (int) (packed >>> 32), () -> name + " length " + length + ": second target differs");
    }

    private static float[] array(VectorFloat<?> v) {
        return ((MemorySegmentVectorFloat) v).array();
    }

    @Test
    void edgeValuesMatchSinglePairBits() {
        var provider = NativeTestSupport.requireNativeProvider();
        var support = provider.getVectorUtilSupport();
        var vts = provider.getVectorTypeSupport();
        for (int length : new int[]{3, 8, 17, 64, 100}) {
            var q = vts.createFloatVector(length);
            for (int i = 0; i < length; i++) q.set(i, i % 3 == 0 ? -0.0f : (i % 3 == 1 ? 1e-30f : -2.5f));
            var targets = new VectorFloat<?>[]{
                    vts.createFloatVector(length),                          // all zeros: cosine is 0/0
                    filled(vts, length, Float.POSITIVE_INFINITY),
                    filled(vts, length, -0.0f),
                    filled(vts, length, 3e38f),                             // squares overflow
                    q.copy()};
            float[] out = new float[targets.length];
            support.dotProduct(q, targets, targets.length, out);
            for (int i = 0; i < targets.length; i++)
                assertEquals(Float.floatToRawIntBits(support.dotProduct(q, targets[i])), Float.floatToRawIntBits(out[i]));
            support.cosine(q, targets, targets.length, out);
            for (int i = 0; i < targets.length; i++)
                assertEquals(Float.floatToRawIntBits(support.cosine(q, targets[i])), Float.floatToRawIntBits(out[i]));
            support.squareDistance(q, targets, targets.length, out);
            for (int i = 0; i < targets.length; i++)
                assertEquals(Float.floatToRawIntBits(support.squareDistance(q, targets[i])), Float.floatToRawIntBits(out[i]));
        }
    }

    private static VectorFloat<?> filled(io.github.jbellis.jvector.vector.types.VectorTypeSupport vts, int length, float value) {
        var v = vts.createFloatVector(length);
        for (int i = 0; i < length; i++) v.set(i, value);
        return v;
    }

    private static VectorFloat<?> randomVector(io.github.jbellis.jvector.vector.types.VectorTypeSupport vts, Random random, int length) {
        var v = vts.createFloatVector(length);
        // a wide spread of magnitudes, so a change in the order of accumulation would show up in the low bits
        for (int i = 0; i < length; i++) v.set(i, (float) (random.nextGaussian() * Math.pow(10, random.nextInt(7) - 3)));
        return v;
    }
}
