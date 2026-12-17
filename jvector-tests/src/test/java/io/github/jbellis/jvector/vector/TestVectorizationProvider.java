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

import com.carrotsearch.randomizedtesting.RandomizedTest;

import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.FloatArray;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.Assert;
import org.junit.Assume;
import org.junit.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.hamcrest.CoreMatchers.instanceOf;


public class TestVectorizationProvider extends RandomizedTest {
    static final boolean hasSimd = VectorizationProvider.vectorModulePresentAndReadable();
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();
    @Test
    public void testSimilarityMetricsFloat() {
        Assume.assumeTrue(hasSimd);

        VectorizationProvider a = new DefaultVectorizationProvider();
        VectorizationProvider b = VectorizationProvider.getInstance();

        VectorFloat<?> v1b = TestUtil.randomVector(getRandom(), 1021); //prime numbers
        VectorFloat<?> v2b = TestUtil.randomVector(getRandom(), 1021); //prime numbers

        var v1a = a.getVectorTypeSupport().createFloatVector(1021);
        var v2a = a.getVectorTypeSupport().createFloatVector(1021);
        for (int i = 0; i < 1021; i++) {
            v1a.set(i, v1b.get(i));
            v2a.set(i, v2b.get(i));
        }

        Assert.assertThat(v1a, instanceOf(FloatArray.class));
        Assert.assertThat(v2a, instanceOf(FloatArray.class));
        Assert.assertArrayEquals(((FloatArray) v1a).array(), getVector(v1a), 0.0001f);
        Assert.assertArrayEquals(((FloatArray) v2a).array(), getVector(v2a), 0.0001f);

        Assert.assertEquals(a.getVectorUtilSupport().dotProduct(v1a,v2a), b.getVectorUtilSupport().dotProduct(v1b, v2b), 0.0001f);
        Assert.assertEquals(a.getVectorUtilSupport().cosine(v1a,v2a), b.getVectorUtilSupport().cosine(v1b, v2b), 0.0001f);
        Assert.assertEquals(a.getVectorUtilSupport().squareDistance(v1a, v2a), b.getVectorUtilSupport().squareDistance(v1b, v2b), 0.0001f);
    }

    /**
     * PQ scoring calls dotProduct on short slices at non-zero offsets, so check every length around the SIMD widths,
     * including a slice exactly as wide as one preferred vector, at several offsets against the scalar provider.
     */
    @Test
    public void testDotProductOnShortSlicesWithOffsets() {
        Assume.assumeTrue(hasSimd);

        VectorizationProvider scalar = new DefaultVectorizationProvider();
        VectorizationProvider simd = VectorizationProvider.getInstance();

        for (int length : new int[] {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64}) {
            for (int offset1 : new int[] {0, 1, 4, 13}) {
                for (int offset2 : new int[] {0, 3, 8}) {
                    VectorFloat<?> simdA = TestUtil.randomVector(getRandom(), offset1 + length + 5);
                    VectorFloat<?> simdB = TestUtil.randomVector(getRandom(), offset2 + length + 5);
                    var scalarA = scalar.getVectorTypeSupport().createFloatVector(simdA.length());
                    var scalarB = scalar.getVectorTypeSupport().createFloatVector(simdB.length());
                    for (int i = 0; i < simdA.length(); i++) {
                        scalarA.set(i, simdA.get(i));
                    }
                    for (int i = 0; i < simdB.length(); i++) {
                        scalarB.set(i, simdB.get(i));
                    }
                    Assert.assertEquals("length=" + length + " offsets=" + offset1 + "," + offset2,
                                        scalar.getVectorUtilSupport().dotProduct(scalarA, offset1, scalarB, offset2, length),
                                        simd.getVectorUtilSupport().dotProduct(simdA, offset1, simdB, offset2, length),
                                        1e-4f);
                }
            }
        }
    }

    @Test
    public void testSimilarityMetricsByte() {
        Assume.assumeTrue(hasSimd);

        VectorizationProvider a = new DefaultVectorizationProvider();
        VectorizationProvider b = VectorizationProvider.getInstance();

        // Use a prime-length vector that is not a multiple of 8 or 16
        int dim = 107;
        byte[] rawA = new byte[dim];
        byte[] rawB = new byte[dim];
        getRandom().nextBytes(rawA);
        getRandom().nextBytes(rawB);

        ByteSequence<?> bsA_scalar = a.getVectorTypeSupport().createByteSequence(rawA);
        ByteSequence<?> bsB_scalar = a.getVectorTypeSupport().createByteSequence(rawB);
        ByteSequence<?> bsA_simd   = b.getVectorTypeSupport().createByteSequence(rawA);
        ByteSequence<?> bsB_simd   = b.getVectorTypeSupport().createByteSequence(rawB);

        Assert.assertEquals(
                a.getVectorUtilSupport().dotProduct(bsA_scalar, bsB_scalar),
                b.getVectorUtilSupport().dotProduct(bsA_simd, bsB_simd),
                0.0001f);
        Assert.assertEquals(
                a.getVectorUtilSupport().squareDistance(bsA_scalar, bsB_scalar),
                b.getVectorUtilSupport().squareDistance(bsA_simd, bsB_simd),
                0.0001f);
        Assert.assertEquals(
                a.getVectorUtilSupport().cosine(bsA_scalar, bsB_scalar),
                b.getVectorUtilSupport().cosine(bsA_simd, bsB_simd),
                0.0001f);
    }

    /**
     * Verifies that the SIMD byte-vector kernels agree with the scalar baseline for
     * several dimensions that stress boundary conditions in the vectorised loops:
     * <ul>
     *   <li>dim=1       — the absolute minimum case</li>
     *   <li>dim=8       — exact multiple of the smallest SIMD lane width</li>
     *   <li>dim=128     — exact multiple of larger lane widths</li>
     *   <li>dim=256     — exact multiple of AVX2/AVX512 lane widths</li>
     *   <li>dim=255     — one less than 256, exposes tail-loop handling</li>
     * </ul>
     */
    @Test
    public void testSimilarityMetricsByteEdgeDimensions() {
        Assume.assumeTrue(hasSimd);

        VectorizationProvider scalar = new DefaultVectorizationProvider();
        VectorizationProvider simd   = VectorizationProvider.getInstance();

        for (int dim : new int[]{1, 8, 128, 255, 256}) {
            byte[] rawA = new byte[dim];
            byte[] rawB = new byte[dim];
            getRandom().nextBytes(rawA);
            getRandom().nextBytes(rawB);

            ByteSequence<?> sA = scalar.getVectorTypeSupport().createByteSequence(rawA);
            ByteSequence<?> sB = scalar.getVectorTypeSupport().createByteSequence(rawB);
            ByteSequence<?> vA = simd.getVectorTypeSupport().createByteSequence(rawA);
            ByteSequence<?> vB = simd.getVectorTypeSupport().createByteSequence(rawB);

            Assert.assertEquals("dotProduct dim=" + dim,
                    scalar.getVectorUtilSupport().dotProduct(sA, sB),
                    simd.getVectorUtilSupport().dotProduct(vA, vB),
                    0.0001f);
            Assert.assertEquals("squareDistance dim=" + dim,
                    scalar.getVectorUtilSupport().squareDistance(sA, sB),
                    simd.getVectorUtilSupport().squareDistance(vA, vB),
                    0.0001f);
            Assert.assertEquals("cosine dim=" + dim,
                    scalar.getVectorUtilSupport().cosine(sA, sB),
                    simd.getVectorUtilSupport().cosine(vA, vB),
                    0.0001f);
        }
    }

    /** The int8 kernels of the int8 graphs: the SIMD provider must give the scalar results exactly. */
    @Test
    public void testInt8DotProductsMatchScalar() {
        Assume.assumeTrue(hasSimd);
        VectorUtilSupport scalar = new DefaultVectorizationProvider().getVectorUtilSupport();
        VectorUtilSupport simd = VectorizationProvider.getInstance().getVectorUtilSupport();
        for (int dim : new int[]{1, 7, 16, 63, 64, 65, 255, 256, 384, 768, 1024, 1031, 1536, 3072}) {
            int stride = dim + 5, count = 7;
            byte[] query = new byte[dim + 3];
            byte[] rows = new byte[count * stride];
            getRandom().nextBytes(query);
            getRandom().nextBytes(rows);
            query[3] = -128;
            rows[1] = -128;
            if (dim > 1024) {
                // keep the pair products small enough that the native pair kernel's float result is exact
                for (int i = 0; i < query.length; i++) query[i] = (byte) (query[i] / 4);
                for (int i = 0; i < rows.length; i++) rows[i] = (byte) (rows[i] / 4);
            }
            int[] want = new int[count], got = new int[count + 1];
            got[count] = 42;
            scalar.int8DotProducts(query, 3, rows, stride, count, dim, want);
            simd.int8DotProducts(query, 3, rows, stride, count, dim, got);
            for (int r = 0; r < count; r++) {
                Assert.assertEquals("rows dim=" + dim + " row=" + r, want[r], got[r]);
                Assert.assertEquals("pair dim=" + dim + " row=" + r, want[r],
                                    simd.int8DotProduct(query, 3, rows, r * stride, dim));
            }
            Assert.assertEquals("wrote past count", 42, got[count]);
        }
    }

    /**
     * SIMD kernels must treat bytes as signed. This test uses vectors whose
     * correct result depends on negative byte values to catch sign-extension bugs.
     */
    @Test
    public void testSimilarityMetricsByteSignHandling() {
        Assume.assumeTrue(hasSimd);

        VectorizationProvider scalar = new DefaultVectorizationProvider();
        VectorizationProvider simd   = VectorizationProvider.getInstance();

        // mix of extreme signed values: max positive 127, min negative -128
        byte[] rawA = new byte[16];
        byte[] rawB = new byte[16];
        for (int i = 0; i < 16; i++) {
            rawA[i] = (i % 2 == 0) ? (byte)  127 : (byte) -128;
            rawB[i] = (i % 2 == 0) ? (byte) -128 : (byte)  127;
        }

        ByteSequence<?> sA = scalar.getVectorTypeSupport().createByteSequence(rawA);
        ByteSequence<?> sB = scalar.getVectorTypeSupport().createByteSequence(rawB);
        ByteSequence<?> vA = simd.getVectorTypeSupport().createByteSequence(rawA);
        ByteSequence<?> vB = simd.getVectorTypeSupport().createByteSequence(rawB);

        Assert.assertEquals("signed dotProduct",
                scalar.getVectorUtilSupport().dotProduct(sA, sB),
                simd.getVectorUtilSupport().dotProduct(vA, vB),
                0.0001f);
        Assert.assertEquals("signed squareDistance",
                scalar.getVectorUtilSupport().squareDistance(sA, sB),
                simd.getVectorUtilSupport().squareDistance(vA, vB),
                0.0001f);
        Assert.assertEquals("signed cosine",
                scalar.getVectorUtilSupport().cosine(sA, sB),
                simd.getVectorUtilSupport().cosine(vA, vB),
                0.0001f);
    }

    @Test
    public void testAssembleAndSum() {
        Assume.assumeTrue(hasSimd);

        VectorizationProvider a = new DefaultVectorizationProvider();
        VectorizationProvider b = VectorizationProvider.getInstance();

        for (int i = 0; i < 1000; i++) {
            VectorFloat<?> v2 = TestUtil.randomVector(getRandom(), 256);

            VectorFloat<?> v3 = vectorTypeSupport.createFloatVector(32);
            byte[] offsets = new byte[32];
            int skipSize = 256/32;
            //Assemble v3 from bits of v2
            for (int j = 0, c = 0; j < 256; j+=skipSize, c++) {
                v3.set(c, v2.get(j));
                offsets[c] = (byte) (c * skipSize);
            }

            Assert.assertThat(v2, instanceOf(FloatArray.class));
            Assert.assertThat(v3, instanceOf(FloatArray.class));
            Assert.assertArrayEquals(((FloatArray) v2).array(), getVector(v2), 0.0001f);
            Assert.assertArrayEquals(((FloatArray) v3).array(), getVector(v3), 0.0001f);

            Assert.assertEquals(a.getVectorUtilSupport().sum(v3), b.getVectorUtilSupport().sum(v3), 0.0001);
            Assert.assertEquals(a.getVectorUtilSupport().sum(v3), a.getVectorUtilSupport().assembleAndSum(v2, 0, vectorTypeSupport.createByteSequence(offsets)), 0.0001);
            Assert.assertEquals(b.getVectorUtilSupport().sum(v3), b.getVectorUtilSupport().assembleAndSum(v2, 0, vectorTypeSupport.createByteSequence(offsets)), 0.0001);
        }
    }

	public static String REQUIRE_SPECIFIC_VECTORIZATION_PROVIDER="Test_RequireSpecificVectorizationProvider";

    /**
     * To run with native-access vector support, use
     * <pre>{@code
     *   -ea
     *   --add-modules jdk.incubator.vector
     *   --enable-native-access=ALL-UNNAMED
     * }</pre>
     *
     * To run with panama support, use
     * <pre>{@code
     *   -ea
     *   --add-modules jdk.incubator.vector
     *   -Djvector.vectorization_provider=panama
     * }</pre>
     *
     * If <pre>{@code -DTest_RequireSpecificVectorizationProvider=<simplename>}</pre>
     * is provided, then this test will error out if the chosen vector support type is different.
     */
    @Test
    public void testVectorSupportTypeIsExpected() {
        VectorizationProvider provider = VectorizationProvider.getInstance();
        System.out.println("PROVIDER: using " + provider.getClass().getSimpleName());

        boolean readable = VectorizationProvider.vectorModulePresentAndReadable();
        System.out.println("VECTOR MODULE READABLE: " + readable);

        String requiredProvider = System.getProperty(REQUIRE_SPECIFIC_VECTORIZATION_PROVIDER);
        if (requiredProvider != null) {
            System.out.println("REQUIRED PROVIDER: " + requiredProvider);
            assertEquals(
                    requiredProvider,
                    provider.getClass().getSimpleName(),
                    "Provider mismatch, " + "required " + requiredProvider + ", detected "
                            + provider.getClass().getSimpleName()
            );
        }
    }

    /**
     * The bulk similarity methods must return exactly what the pairwise ones do, for every provider, at lengths around
     * the SIMD widths (where the pairwise methods change path) and at counts that leave a partial batch.
     */
    @Test
    public void testBulkSimilarityEqualsPairwise() throws Exception {
        var providers = new java.util.ArrayList<VectorizationProvider>();
        providers.add(new DefaultVectorizationProvider());
        providers.add(VectorizationProvider.getInstance());
        if (hasSimd) {
            providers.add((VectorizationProvider) Class.forName("io.github.jbellis.jvector.vector.PanamaVectorizationProvider")
                                                       .getConstructor().newInstance());
        }
        int[] lengths = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 47, 48, 49, 63, 64, 65, 100, 1021, 1024};
        for (var provider : providers) {
            var vts = provider.getVectorTypeSupport();
            var util = provider.getVectorUtilSupport();
            for (int length : lengths) {
                var q = copyOf(vts, TestUtil.randomVector(getRandom(), length));
                for (int count = 0; count <= 9; count++) {
                    VectorFloat<?>[] targets = new VectorFloat<?>[count + 1];
                    for (int i = 0; i < count; i++) {
                        targets[i] = copyOf(vts, TestUtil.randomVector(getRandom(), length));
                    }
                    float[] dot = new float[count + 1], cosine = new float[count + 1], l2 = new float[count + 1];
                    util.dotProduct(q, targets, count, dot);
                    util.cosine(q, targets, count, cosine);
                    util.squareDistance(q, targets, count, l2);
                    for (int i = 0; i < count; i++) {
                        String where = provider.getClass().getSimpleName() + " length=" + length + " count=" + count + " i=" + i;
                        double absDot = 0, qq = 0, tt = 0, sq = 0;
                        for (int j = 0; j < length; j++) {
                            double a = q.get(j), b = targets[i].get(j);
                            absDot += Math.abs(a * b); qq += a * a; tt += b * b; sq += (a - b) * (a - b);
                        }
                        float cos = util.cosine(q, targets[i]);
                        assertSameScore(where + " dot", util.dotProduct(q, targets[i]), dot[i], length, absDot);
                        assertSameScore(where + " cosine", cos, cosine[i], length, absDot / Math.sqrt(qq * tt) + Math.abs(cos));
                        assertSameScore(where + " l2", util.squareDistance(q, targets[i]), l2[i], length, sq);
                    }
                }
            }
        }
    }

    // The Vector API leaves the order of a float lane reduction (reduceLanes(ADD)) unspecified, and the interpreter,
    // C1 and C2 can reduce in different orders (seen on aarch64 and on x86 with JDK 25), so the same pairwise call can
    // give different bits depending on which JIT tier runs it; the test passes interpreted only. Allow the worst-case
    // difference between two summation orders of the same n terms, 2 * n * eps * sum(|term|). A wrong target or
    // accumulator is off by far more.
    private static void assertSameScore(String where, float expected, float actual, int n, double scale) {
        Assert.assertEquals(where, expected, actual, 2.0 * n * Math.ulp(1.0f) * scale);
    }

    private static VectorFloat<?> copyOf(VectorTypeSupport vts, VectorFloat<?> v) {
        var copy = vts.createFloatVector(v.length());
        for (int i = 0; i < v.length(); i++) {
            copy.set(i, v.get(i));
        }
        return copy;
    }

    private static float[] getVector(VectorFloat<?> vf) {
        final float[] arr = new float[vf.length()];
        for (int i = 0; i < vf.length(); ++i) {
            arr[i] = vf.get(i);
        }
        return arr;
    }
}
