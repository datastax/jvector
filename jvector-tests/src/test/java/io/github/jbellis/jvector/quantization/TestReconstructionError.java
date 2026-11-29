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

package io.github.jbellis.jvector.quantization;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.vector.NVQReferenceDecoder;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import static io.github.jbellis.jvector.TestUtil.createRandomVectors;
import static org.junit.Assert.assertEquals;

@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestReconstructionError extends RandomizedTest {
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();

    private Path testDirectory;

    @Before
    public void setup() throws IOException {
        testDirectory = Files.createTempDirectory(this.getClass().getSimpleName());
    }

    @After
    public void tearDown() {
        TestUtil.deleteQuietly(testDirectory);
    }

    @Test
    public void testProductQuantizationErrorMatchesStoredCodes() {
        // 100 dimensions in 7 subspaces gives subvectors of unequal width
        int[][] dimensionsAndSubspaces = {{32, 8}, {100, 7}};
        for (int[] config : dimensionsAndSubspaces) {
            int dimensions = config[0];
            var ravv = new ListRandomAccessVectorValues(createRandomVectors(1_000, dimensions), dimensions);
            var ravvTest = new ListRandomAccessVectorValues(createRandomVectors(50, dimensions), dimensions);
            for (boolean center : new boolean[] {false, true}) {
                for (float threshold : new float[] {KMeansPlusPlusClusterer.UNWEIGHTED, 0.2f}) {
                    var pq = ProductQuantization.compute(ravv, config[1], 256, center, threshold);
                    double[] errors = pq.reconstructionErrors(ravvTest);
                    for (int i = 0; i < ravvTest.size(); i++) {
                        var vector = ravvTest.getVector(i);
                        double expected = codedSquaredError(pq, vector, threshold == KMeansPlusPlusClusterer.UNWEIGHTED) / dimensions;
                        // only the float rounding of the differences and their sum separates the two
                        double tolerance = dimensions * Math.ulp(1f) * expected;
                        assertEquals(expected, pq.reconstructionError(vector), tolerance);
                        assertEquals(expected, errors[i], tolerance);
                    }
                }
            }
        }
    }

    /**
     * Encodes the vector and returns the squared distance from the stored codes' centroids to the vector, relative
     * to the global centroid if any. Without anisotropic weighting, also checks that each stored code is the
     * subspace's nearest centroid.
     */
    private static double codedSquaredError(ProductQuantization pq, VectorFloat<?> vector, boolean nearest) {
        var code = pq.encode(vector);
        var centroid = pq.getGlobalCentroid();
        double sum = 0;
        for (int m = 0; m < pq.getSubspaceCount(); m++) {
            int width = pq.getSubvectorSize(m);
            int offset = pq.subvectorSizesAndOffsets[m][1];
            var codebook = pq.getCodebookVector(m);
            double[] distances = new double[pq.getClusterCount()];
            for (int c = 0; c < distances.length; c++) {
                for (int d = 0; d < width; d++) {
                    float x = vector.get(offset + d);
                    if (centroid != null) x -= centroid.get(offset + d);
                    double diff = (double) codebook.get(c * width + d) - x;
                    distances[c] += diff * diff;
                }
            }
            double chosen = distances[Byte.toUnsignedInt(code.get(m))];
            if (nearest) {
                double min = Arrays.stream(distances).min().getAsDouble();
                assertEquals("subspace " + m + " code is not the nearest centroid", min, chosen, width * Math.ulp(1f) * chosen);
            }
            sum += chosen;
        }
        return sum;
    }

    @Test
    public void testBinaryQuantizationErrorMatchesStoredBits() {
        // (0.6, -0.8) restores to (0.7, -0.7), giving a mean squared error of 0.01.
        var bq = new BinaryQuantization(2);
        var v = vectorTypeSupport.createFloatVector(2);
        assertEquals(0, bq.reconstructionError(v), 0);
        v.set(0, 0.6f);
        v.set(1, -0.6f);
        assertEquals(0, bq.reconstructionError(v), 0);
        v.set(1, -0.8f);
        assertEquals(0.01, bq.reconstructionError(v), 1e-6);

        // 100 dimensions spans two 64-bit words of the encoding
        for (int dimensions : new int[] {32, 100}) {
            bq = new BinaryQuantization(dimensions);
            var ravv = new ListRandomAccessVectorValues(createRandomVectors(50, dimensions), dimensions);
            double[] errors = bq.reconstructionErrors(ravv);
            for (int i = 0; i < ravv.size(); i++) {
                var vector = ravv.getVector(i);
                long[] bits = bq.encode(vector);
                double scale = 0;
                for (int d = 0; d < dimensions; d++) {
                    scale += Math.abs(vector.get(d));
                }
                scale /= dimensions;
                double sum = 0;
                for (int d = 0; d < dimensions; d++) {
                    double restored = (bits[d / 64] >>> (d % 64) & 1) == 1 ? scale : -scale;
                    double diff = restored - vector.get(d);
                    sum += diff * diff;
                }
                double expected = sum / dimensions;
                assertEquals(expected, bq.reconstructionError(vector), 1e-6 * expected);
                assertEquals(expected, errors[i], 1e-6 * expected);
            }
        }
    }

    @Test
    public void testNVQuantizationErrorMatchesDecodedVector() {
        // Subvectors of 16, 34 and 135 dimensions: the longer ones exercise both the vectorized loop and the
        // scalar tail of the SIMD distance kernels at every vector width.
        int[][] dimensionsAndSubvectors = {{32, 2}, {100, 3}, {270, 2}};
        for (int[] config : dimensionsAndSubvectors) {
            int dimensions = config[0];
            var ravv = new ListRandomAccessVectorValues(createRandomVectors(200, dimensions), dimensions);
            var ravvTest = new ListRandomAccessVectorValues(createRandomVectors(50, dimensions), dimensions);
            NVQuantization nvq = NVQuantization.compute(ravv, config[1]);

            double[] errors = nvq.reconstructionErrors(ravvTest);
            for (int i = 0; i < ravvTest.size(); i++) {
                var vector = ravvTest.getVector(i);
                double[] reference = decodedSquaredError(nvq, vector);
                double expected = reference[0] / dimensions;
                // Two rounding sources separate the provider's result from the reference: summing at most
                // `dimensions` positive float terms (relative error below dimensions * ulp(1)), and decoded
                // values that providers may round differently (bounded by NVQReferenceDecoder.decodeSlack8bit).
                // Each residual is a small difference of two much larger numbers, so a decoded value off by e
                // changes its squared term by about 2 * |residual| * e; reference[1] sums that over all dimensions.
                double tolerance = dimensions * Math.ulp(1f) * expected + reference[1] / dimensions;
                assertEquals(expected, nvq.reconstructionError(vector), tolerance);
                assertEquals(expected, errors[i], tolerance);
            }
        }
    }

    /**
     * Encodes the vector, decodes every code with the scalar reference and returns the squared distance to
     * the mean-centered vector that NVQ encodes, followed by the change in that distance that legitimate
     * rounding differences in the decoded values can cause. Comparing in the centered space keeps the float rounding
     * of the centering, which is larger than these small errors, out of the check.
     */
    private static double[] decodedSquaredError(NVQuantization nvq, VectorFloat<?> vector) {
        var encoded = nvq.encode(vector);
        double sum = 0;
        double decodeSlack = 0;
        for (int s = 0; s < encoded.subVectors.length; s++) {
            var sv = encoded.subVectors[s];
            int offset = nvq.subvectorSizesAndOffsets[s][1];
            for (int d = 0; d < sv.originalDimensions; d++) {
                int code = Byte.toUnsignedInt(sv.bytes.get(d));
                float decoded = NVQReferenceDecoder.decode8bit(code, sv.growthRate, sv.midpoint, sv.minValue, sv.maxValue);
                float centered = vector.get(offset + d) - nvq.globalMean.get(offset + d);
                double diff = (double) decoded - centered;
                sum += diff * diff;
                decodeSlack += 2 * Math.abs(diff) * NVQReferenceDecoder.decodeSlack8bit(code, sv.growthRate, sv.midpoint, sv.minValue, sv.maxValue);
            }
        }
        return new double[] {sum, decodeSlack};
    }
}
