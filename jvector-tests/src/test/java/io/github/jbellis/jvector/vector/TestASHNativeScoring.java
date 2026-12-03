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

import io.github.jbellis.jvector.quantization.ASHScorer;
import io.github.jbellis.jvector.quantization.FusedASHLayout;
import java.util.Arrays;
import java.util.Random;
import org.junit.Test;

import static org.junit.Assert.*;

/** Native array contracts, layout tails, IEEE headers, and critical/ordinary FFM agreement. */
public class TestASHNativeScoring {
    @Test
    public void nativeNeighborhoodMatchesDecodedLutForWidthsTailsAndHeaders() {
        var backend = VectorizationProvider.getInstance().getVectorUtilSupport();
        org.junit.Assume.assumeTrue(backend.supportsAshNeighborhoodScoring());
        var random = new Random(527399);
        for (int groups : new int[] {1, 2, 7, 8, 9, 16, 17, 33, 65, 128, 256, 512, 1536}) {
            float[] lut = new float[groups * 16];
            for (int i = 0; i < lut.length; i++) lut[i] = random.nextFloat() - .5f;
            for (int blockSize : new int[] {8, 16, 32}) {
                for (int capacity : new int[] {1, 7, 23, 32, 37, 64, 128, 129}) {
                    // Four bits/dimension makes quantizedDim equal to the group count.
                    byte[] codes = new byte[FusedASHLayout.featureSize(capacity, groups, 4, blockSize)];
                    random.nextBytes(codes);
                    for (int lane = 0; lane < capacity; lane++) {
                        int offset = FusedASHLayout.blockOffset(lane / blockSize, groups, 4, blockSize);
                        FusedASHLayout.writeLaneHeader(codes, offset, lane % blockSize, groups, 4, blockSize,
                                random.nextFloat(), random.nextFloat() - .5f, (byte) 0);
                    }
                    float landmarkDot = random.nextFloat() - .5f;
                    float[] actual = new float[capacity + 1];
                    actual[capacity] = Float.NaN;
                    backend.ashScoreNeighborhood(codes, groups, blockSize, capacity, lut, landmarkDot, actual);
                    for (int lane = 0; lane < capacity; lane++) {
                        int offset = FusedASHLayout.blockOffset(lane / blockSize, groups, 4, blockSize);
                        float expected = ASHScorer.toSimilarity(FusedASHLayout.scoreLane(
                                codes, offset, lane % blockSize, groups, 4, blockSize, lut, new float[] {landmarkDot}));
                        assertEquals("groups=" + groups + " B=" + blockSize + " capacity=" + capacity + " lane=" + lane,
                                expected, actual[lane], 3e-5f + 3e-5f * Math.abs(expected));
                    }
                    assertTrue(Float.isNaN(actual[capacity]));
                    int header = FusedASHLayout.blockOffset(0, groups, 4, blockSize);
                    // Isolate half conversion from cancellation and reduction-order error.
                    float[] headerLut = new float[lut.length];
                    Arrays.fill(headerLut, .25f);
                    for (float scale : new float[] {Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 0f,
                                 -0f, 0x1.0p-24f, 0x1.0p-14f, 65504f}) {
                        FusedASHLayout.writeLaneHeader(codes, header, 0, groups, 4, blockSize, scale, 0f, (byte) 0);
                        backend.ashScoreNeighborhood(
                                codes, groups, blockSize, capacity, headerLut, landmarkDot, actual);
                        float expected = ASHScorer.toSimilarity(FusedASHLayout.scoreLane(
                                codes, header, 0, groups, 4, blockSize, headerLut, new float[] {landmarkDot}));
                        if (Float.isNaN(expected))
                            assertTrue(Float.isNaN(actual[0]));
                        else
                            assertEquals("scale=" + scale + " groups=" + groups, expected, actual[0],
                                    Float.isInfinite(expected) ? 0f : 3e-5f + 3e-5f * Math.abs(expected));
                    }
                    FusedASHLayout.writeLaneHeader(codes, header, 0, groups, 4, blockSize, 1f, 0f, (byte) 1);
                    assertThrows(IllegalStateException.class,
                            ()
                                    -> backend.ashScoreNeighborhood(
                                            codes, groups, blockSize, capacity, lut, landmarkDot, actual));
                }
            }
        }
    }

    /** The EUCLIDEAN kernel equals the DOT_PRODUCT kernel's estimate mapped to 1 / (1 + max(0, k * e)). */
    @Test
    public void euclideanNeighborhoodMatchesDotProductKernelOnTheEuclideanScale() {
        var backend = VectorizationProvider.getInstance().getVectorUtilSupport();
        org.junit.Assume.assumeTrue(backend.supportsAshEuclideanNeighborhoodScoring());
        var random = new Random(20261120);
        for (int groups : new int[] {1, 7, 16, 17, 65, 384}) {
            float[] lut = new float[groups * 16];
            for (int i = 0; i < lut.length; i++) lut[i] = (random.nextFloat() - .5f) / (float) Math.sqrt(groups);
            for (int blockSize : new int[] {8, 16, 32}) {
                for (int capacity : new int[] {1, 23, 32, 37, 64}) {
                    byte[] codes = new byte[FusedASHLayout.featureSize(capacity, groups, 4, blockSize)];
                    random.nextBytes(codes);
                    for (int lane = 0; lane < capacity; lane++) {
                        int offset = FusedASHLayout.blockOffset(lane / blockSize, groups, 4, blockSize);
                        FusedASHLayout.writeLaneHeader(codes, offset, lane % blockSize, groups, 4, blockSize,
                                random.nextFloat(), random.nextFloat() - .5f, (byte) 0);
                    }
                    float landmarkDot = random.nextFloat() - .5f;
                    float[] dot = new float[capacity];
                    backend.ashScoreNeighborhood(codes, groups, blockSize, capacity, lut, landmarkDot, dot);
                    // k = -2 / unit^2 for power-of-two units 1/2, 1, 2 and 32.
                    for (float k : new float[] {-8f, -2f, -.5f, -0x1.0p-9f}) {
                        float[] actual = new float[capacity + 1];
                        actual[capacity] = Float.NaN;
                        backend.ashScoreNeighborhoodEuclidean(codes, groups, blockSize, capacity, lut, landmarkDot, k,
                                actual);
                        for (int lane = 0; lane < capacity; lane++) {
                            float estimate = 2f * dot[lane] - 1f;
                            float expected = 1f / (1f + Math.max(0f, k * estimate));
                            assertEquals("groups=" + groups + " B=" + blockSize + " k=" + k + " lane=" + lane,
                                    expected, actual[lane], 1e-6f + 1e-5f * expected * expected
                                                                    * Math.abs(k) * (1f + Math.abs(estimate)));
                        }
                        assertTrue(Float.isNaN(actual[capacity]));
                    }
                }
            }
        }
        float[] lut = new float[16];
        byte[] codes = new byte[FusedASHLayout.featureSize(8, 1, 4, 8)];
        for (float k : new float[] {0f, 1f, Float.NEGATIVE_INFINITY, Float.NaN}) {
            assertThrows(IllegalArgumentException.class,
                    () -> backend.ashScoreNeighborhoodEuclidean(codes, 1, 8, 8, lut, 0f, k, new float[8]));
        }
    }

    @Test
    public void nativeEntryRejectsInvalidShapesBeforeFFM() {
        var backend = VectorizationProvider.getInstance().getVectorUtilSupport();
        org.junit.Assume.assumeTrue(backend.supportsAshNeighborhoodScoring());
        var codes = new byte[192]; // one code row + five header bytes per lane, B32
        var lut = new float[16];
        var out = new float[32];
        assertThrows(
                IllegalArgumentException.class, () -> backend.ashScoreNeighborhood(codes, 0, 32, 32, lut, 0f, out));
        assertThrows(
                IllegalArgumentException.class, () -> backend.ashScoreNeighborhood(codes, 1, 31, 32, lut, 0f, out));
        assertThrows(IndexOutOfBoundsException.class,
                () -> backend.ashScoreNeighborhood(new byte[0], 1, 32, 32, lut, 0f, out));
        assertThrows(IndexOutOfBoundsException.class,
                () -> backend.ashScoreNeighborhood(codes, 1, 32, 32, new float[15], 0f, out));
        assertThrows(IndexOutOfBoundsException.class,
                () -> backend.ashScoreNeighborhood(codes, 1, 32, 32, lut, 0f, new float[31]));
        assertThrows(IndexOutOfBoundsException.class,
                () -> backend.ashScoreNeighborhood(codes, Integer.MAX_VALUE, 32, 32, lut, 0f, out));
        float[] shared = new float[32];
        assertThrows(IllegalArgumentException.class,
                () -> backend.ashScoreNeighborhood(codes, 1, 32, 32, shared, 0f, shared));
        assertThrows(NullPointerException.class, () -> backend.ashScoreNeighborhood(null, 1, 32, 32, lut, 0f, out));
    }

    /** The native block kernel scores lane-interleaved codes against one table as the scalar definition does, for every width, tail and lane count. */
    @Test
    public void nativeBlockTableScoringMatchesTheScalarDefinition() {
        var backend = VectorizationProvider.getInstance().getVectorUtilSupport();
        boolean nativeBackend = backend.getClass().getSimpleName().startsWith("Native") && backend.supportsAshLutScoring();
        if (Boolean.getBoolean("jvector.test.requireAshSimd")) {
            assertTrue("Test must execute the native backend: " + backend.getClass(), nativeBackend);
        }
        org.junit.Assume.assumeTrue(nativeBackend);
        var random = new Random(7331);
        // stride 64 with count 64 puts the widest blocks past MAX_CRITICAL_WORK, so the ordinary downcall runs too
        for (int groups : new int[] {1, 2, 3, 7, 8, 9, 16, 31, 32, 33, 64, 191, 192, 384, 1536}) {
            for (int stride : new int[] {32, 48, 64}) {
                int pairs = (groups + 1) / 2;
                byte[] codes = new byte[pairs * stride + 3];   // trailing bytes past the last pair must be ignored
                random.nextBytes(codes);
                float[] lut = new float[groups * 16 + 5];
                for (int i = 0; i < lut.length; i++) lut[i] = (float) random.nextGaussian();
                for (int lane : new int[] {0, 5, 31}) {
                    for (int count : new int[] {1, 2, 15, 16, 17, 32, 64}) {
                        if (lane + count > stride) continue;
                        float[] expected = new float[count + 2], actual = new float[count + 2];
                        Arrays.fill(expected, 42f); Arrays.fill(actual, 42f);
                        ASHLutScoring.score(codes, 0, groups, stride, lane, count, lut, expected, 1);
                        backend.ashLutScore(codes, 0, groups, stride, lane, count, lut, actual, 1);
                        for (int i = 0; i < expected.length; i++) {
                            float tolerance = 1e-5f * (1 + Math.abs(expected[i])) * Math.max(1, groups / 64);
                            assertEquals("groups=" + groups + " stride=" + stride + " lane=" + lane + " count=" + count + " out=" + i, expected[i], actual[i], tolerance);
                        }
                    }
                }
                // an offset into the code array
                float[] viaOffset = new float[4], viaZero = new float[4];
                byte[] shifted = new byte[codes.length + 11];
                System.arraycopy(codes, 0, shifted, 11, codes.length);
                backend.ashLutScore(codes, 0, groups, stride, 0, 4, lut, viaZero, 0);
                backend.ashLutScore(shifted, 11, groups, stride, 0, 4, lut, viaOffset, 0);
                assertArrayEquals("offset " + groups, viaZero, viaOffset, 0f);
            }
        }
    }

    /** The native table build is bit-identical to the scalar definition for every width, including the sign of zero and specials. */
    @Test
    public void nativeQueryTableIsBitIdenticalToTheDefinition() {
        var backend = VectorizationProvider.getInstance().getVectorUtilSupport();
        boolean nativeBackend = backend.getClass().getSimpleName().startsWith("Native") && backend.supportsAshQueryLutBuild();
        if (Boolean.getBoolean("jvector.test.requireAshSimd")) {
            assertTrue("Test must execute the native backend: " + backend.getClass(), nativeBackend);
        }
        org.junit.Assume.assumeTrue(nativeBackend);
        var random = new Random(99);
        float[] specials = {0f, -0f, Float.MIN_VALUE, -Float.MIN_VALUE, Float.MAX_VALUE, -Float.MAX_VALUE, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN, 1e-30f, -3.25f};
        for (int bits : new int[] {1, 2, 4}) {
            int dimsPerGroup = bits == 4 ? 1 : bits == 2 ? 2 : 4;
            // 5000 groups is 80,000 table entries, past MAX_CRITICAL_WORK, so the ordinary downcall runs too
            for (int groups : new int[] {1, 2, 3, 16, 17, 96, 192, 384, 1536, 5000}) {
                for (int trial = 0; trial < 6; trial++) {
                    float[] q = new float[groups * dimsPerGroup + 2];
                    for (int i = 0; i < q.length; i++) q[i] = trial % 3 == 0 ? specials[random.nextInt(specials.length)] : (float) random.nextGaussian();
                    float[] expected = new float[groups * 16 + 3], actual = new float[groups * 16 + 3];
                    Arrays.fill(expected, 42f); Arrays.fill(actual, 42f);
                    scalarTable(q, groups, bits, expected);
                    backend.ashBuildQueryLut(q, groups, bits, actual);
                    for (int i = 0; i < expected.length; i++) {
                        assertTrue("bits=" + bits + " groups=" + groups + " entry=" + i + ": " + expected[i] + " vs " + actual[i],
                                   Float.floatToRawIntBits(expected[i]) == Float.floatToRawIntBits(actual[i]) || (Float.isNaN(expected[i]) && Float.isNaN(actual[i])));
                    }
                }
            }
        }
    }

    /**
     * The Panama backend's table build against the same definition. Wherever the native library loads it shadows the
     * Panama support, so the provider never hands it out and nothing else exercises it; the instance is made directly.
     */
    @Test
    public void panamaQueryTableIsBitIdenticalToTheDefinition() throws Exception {
        VectorUtilSupport panama = null;
        try {
            var ctor = Class.forName("io.github.jbellis.jvector.vector.PanamaVectorUtilSupport").getDeclaredConstructor();
            ctor.setAccessible(true);
            panama = (VectorUtilSupport) ctor.newInstance();
        } catch (Throwable absent) {
            // not on the classpath, or no Vector API module on this execution
        }
        org.junit.Assume.assumeTrue(panama != null && panama.supportsAshQueryLutBuild());
        var random = new Random(4242);
        for (int bits : new int[] {1, 2, 4}) {
            int dimsPerGroup = bits == 4 ? 1 : bits == 2 ? 2 : 4;
            for (int groups : new int[] {1, 2, 3, 16, 17, 96, 192, 384, 1536}) {
                float[] q = new float[groups * dimsPerGroup + 2];
                for (int i = 0; i < q.length; i++) q[i] = (float) random.nextGaussian();
                float[] expected = new float[groups * 16 + 3], actual = new float[groups * 16 + 3];
                Arrays.fill(expected, 42f); Arrays.fill(actual, 42f);
                scalarTable(q, groups, bits, expected);
                panama.ashBuildQueryLut(q, groups, bits, actual);
                for (int i = 0; i < expected.length; i++) {
                    assertTrue("bits=" + bits + " groups=" + groups + " entry=" + i + ": " + expected[i] + " vs " + actual[i],
                               Float.floatToRawIntBits(expected[i]) == Float.floatToRawIntBits(actual[i]));
                }
            }
        }
    }

    /** FusedASHLayout.buildQueryLut's definition: 0 + q[d0] * level0 + q[d1] * level1 + ..., products and sums in slot order. */
    private static void scalarTable(float[] q, int groups, int bits, float[] lut) {
        int dimsPerGroup = bits == 4 ? 1 : bits == 2 ? 2 : 4;
        for (int g = 0; g < groups; g++) {
            for (int nibble = 0; nibble < 16; nibble++) {
                float sum = 0f;
                for (int slot = 0; slot < dimsPerGroup; slot++) {
                    int field = (nibble >>> (slot * bits)) & ((1 << bits) - 1);
                    sum += q[g * dimsPerGroup + slot] * FusedASHLayout.projectionLevel(field, bits);
                }
                lut[g * 16 + nibble] = sum;
            }
        }
    }
}
