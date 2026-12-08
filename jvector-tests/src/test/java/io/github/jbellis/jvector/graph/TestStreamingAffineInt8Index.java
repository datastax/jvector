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

package io.github.jbellis.jvector.graph;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.List;
import java.util.concurrent.locks.LockSupport;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/**
 * The mean of a streaming AINT8 index: fixed from the sample at the training count, and the running mean of every
 * vector added handed on, combined with the mean the index started from (of unit-length vectors for COSINE).
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestStreamingAffineInt8Index extends RandomizedTest {
    private static final int DIM = 32;

    /** The mean of {@code data[from, to)}, each vector scaled to unit length when {@code unit}. */
    private static double[] meanOf(List<VectorFloat<?>> data, int from, int to, boolean unit) {
        double[] sum = new double[DIM];
        for (int i = from; i < to; i++) {
            var v = data.get(i);
            double scale = unit ? 1 / Math.sqrt(VectorUtil.dotProduct(v, v)) : 1;
            for (int d = 0; d < DIM; d++) sum[d] += v.get(d) * scale;
        }
        for (int d = 0; d < DIM; d++) sum[d] /= to - from;
        return sum;
    }

    private static void assertMean(String what, double[] expected, VectorFloat<?> actual) {
        for (int d = 0; d < DIM; d++) assertEquals(what + " dimension " + d, expected[d], actual.get(d), 1e-5);
    }

    private static StreamingAffineInt8Index cold(List<VectorFloat<?>> data, VectorSimilarityFunction vsf,
                                                 int trainingCount) {
        var options = new StreamingAffineInt8Index.Options();
        options.trainingCount = trainingCount;
        return StreamingAffineInt8Index.coldStart(new ListRandomAccessVectorValues(data, DIM), vsf,
                TestStreamingTrainedIndexes.builders(false), options);
    }

    @Test
    public void aColdIndexFixesTheMeanOfItsSampleAndHandsOnTheMeanOfEveryVector() {
        var data = TestStreamingTrainedIndexes.vectors(3000, 11);
        for (var vsf : VectorSimilarityFunction.values()) {
            boolean unit = vsf == VectorSimilarityFunction.COSINE;
            var index = cold(data, vsf, 1000);
            for (int i = 0; i < 999; i++) index.add(i);
            assertNull(vsf + ": no model while cold", index.model());
            // The training count is reached on this insert, so the sample is exactly the first 1000 vectors.
            index.add(999);
            while (index.isTraining()) LockSupport.parkNanos(1_000_000);
            assertTrue(vsf.toString(), index.hasModel());
            assertMean(vsf + " fixed mean", meanOf(data, 0, 1000, unit), index.codes().getCompressor().mean());
            for (int i = 1000; i < data.size(); i++) index.add(i);
            // The fixed mean does not move; the handed-on mean is of every vector added.
            assertMean(vsf + " fixed mean after", meanOf(data, 0, 1000, unit), index.codes().getCompressor().mean());
            var model = index.model();
            assertEquals(data.size(), model.count());
            assertMean(vsf + " handed-on mean", meanOf(data, 0, data.size(), unit), model.mean());
            index.close();
        }
    }

    @Test
    public void aWarmIndexCentersOnItsModelAndHandsOnTheCombinedMean() {
        var first = TestStreamingTrainedIndexes.vectors(1500, 12);
        var second = TestStreamingTrainedIndexes.vectors(500, 13);
        for (var vsf : VectorSimilarityFunction.values()) {
            boolean unit = vsf == VectorSimilarityFunction.COSINE;
            var cold = cold(first, vsf, 1000);
            for (int i = 0; i < first.size(); i++) cold.add(i);
            while (cold.isTraining()) LockSupport.parkNanos(1_000_000);
            var model = cold.model();
            cold.close();

            assertEquals(vsf, model.similarityFunction());
            var warm = StreamingAffineInt8Index.withModel(new ListRandomAccessVectorValues(second, DIM), model,
                    TestStreamingTrainedIndexes.builders(false), new StreamingAffineInt8Index.Options());
            assertTrue(warm.hasModel());
            assertEquals(vsf + ": the model's similarity is the index's", vsf, warm.similarityFunction());
            assertMean(vsf + " warm mean", meanOf(first, 0, first.size(), unit), warm.codes().getCompressor().mean());
            assertEquals(vsf + ": no vectors added yet", model.count(), warm.model().count());
            for (int i = 0; i < second.size(); i++) warm.add(i);
            var combined = warm.model();
            assertEquals(first.size() + second.size(), combined.count());
            double[] a = meanOf(first, 0, first.size(), unit), b = meanOf(second, 0, second.size(), unit);
            double[] expected = new double[DIM];
            for (int d = 0; d < DIM; d++)
                expected[d] = (a[d] * first.size() + b[d] * second.size()) / (first.size() + second.size());
            assertMean(vsf + " combined mean", expected, combined.mean());
            warm.close();
        }
    }

    @Test
    public void aModelOfAnotherDimensionIsRejected() {
        var data = TestStreamingTrainedIndexes.vectors(10, 14);
        var other = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(DIM + 1);
        var model = new StreamingAffineInt8Index.Model(other, 1, VectorSimilarityFunction.DOT_PRODUCT);
        assertThrows(IllegalArgumentException.class, () -> StreamingAffineInt8Index.withModel(
                new ListRandomAccessVectorValues(data, DIM), model,
                TestStreamingTrainedIndexes.builders(false), new StreamingAffineInt8Index.Options()));
        assertThrows(IllegalArgumentException.class,
                () -> new StreamingAffineInt8Index.Model(other, 0, VectorSimilarityFunction.DOT_PRODUCT));
    }
}
