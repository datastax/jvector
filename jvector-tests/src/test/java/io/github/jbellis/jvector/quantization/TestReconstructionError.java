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
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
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
import java.util.List;
import java.util.NoSuchElementException;
import java.util.OptionalDouble;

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
    public void testReconstructionError_withProductQuantization() {
        testReconstructionError_withProductQuantization(1_000, 1.15, 2.6);
        testReconstructionError_withProductQuantization(10_000, 0.15, 0.36);
    }

    public void testReconstructionError_withProductQuantization(int nVectors, double toleranceAvg, double toleranceVar) {
        int dimensions = 32;
        var ravv = new ListRandomAccessVectorValues(createRandomVectors(nVectors,  dimensions), dimensions);
        var ravvTest = new ListRandomAccessVectorValues(createRandomVectors(nVectors,  dimensions), dimensions);

        ProductQuantization pq = ProductQuantization.compute(ravv, 8, 256, true);

        compareErrors(pq, ravv, ravvTest, toleranceAvg, toleranceVar);
    }

    @Test
    public void testBinaryQuantizationErrorMatchesStoredBits() {
        // (0.6, -0.8) encodes to bits (1, 0), which restore to (1, 0): ((1 - 0.6)^2 + (0 + 0.8)^2) / 2 = 0.4
        var bq = new BinaryQuantization(2);
        var v = vectorTypeSupport.createFloatVector(2);
        v.set(0, 0.6f);
        v.set(1, -0.8f);
        assertEquals(0.4, bq.reconstructionError(v), 1e-6);

        // 100 dimensions spans two 64-bit words of the encoding
        for (int dimensions : new int[] {32, 100}) {
            bq = new BinaryQuantization(dimensions);
            var ravv = new ListRandomAccessVectorValues(createRandomVectors(50, dimensions), dimensions);
            double[] errors = bq.reconstructionErrors(ravv);
            for (int i = 0; i < ravv.size(); i++) {
                var vector = ravv.getVector(i);
                long[] bits = bq.encode(vector);
                double sum = 0;
                for (int d = 0; d < dimensions; d++) {
                    double restored = (bits[d / 64] >>> (d % 64) & 1) == 1 ? 1 : 0;
                    double diff = restored - vector.get(d);
                    sum += diff * diff;
                }
                double expected = sum / dimensions;
                // only the float rounding of each difference separates the two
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

    void compareErrors(VectorCompressor<?> compressor, RandomAccessVectorValues sample1, RandomAccessVectorValues sample2, double toleranceAvg, double toleranceVar) {
        double[] errors1 = compressor.reconstructionErrors(sample1);
        double averageError1 = Arrays.stream(errors1).average().getAsDouble();
        double varError1 = Arrays.stream(errors1).map(x -> (x - averageError1) * (x - averageError1)).average().getAsDouble();

        double[] errors2 = compressor.reconstructionErrors(sample2);
        double averageError2 = Arrays.stream(errors2).average().getAsDouble();
        double varError2 = Arrays.stream(errors2).map(x -> (x - averageError2) * (x - averageError2)).average().getAsDouble();

        // Both ratios are 1 plus the generalization gap (PQ fits its codebooks to sample1) plus sampling noise
        // between two random samples of n vectors. The noise has a standard deviation that scales as 1/sqrt(n)
        // (about CV * sqrt(2/n) for the mean ratio and sqrt(2 * (kurtosis - 1) / n) for the variance ratio).
        // Each tolerance is the expected gap plus six of those standard deviations, so that a fresh
        // random seed essentially never fails the check by chance.
        assertEquals(1, averageError2 / averageError1, toleranceAvg);
        assertEquals(1, varError2 / varError1, toleranceVar);
    }
}
