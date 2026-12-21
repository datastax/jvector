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

import dev.ludovic.netlib.blas.NativeBLAS;
import dev.ludovic.netlib.lapack.NativeLAPACK;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.util.LinearAlgebra;
import io.github.jbellis.jvector.vector.NativeLinearAlgebra;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ASH training through FFM, with every matrix in native buffers, produces the same model as through netlib's
 * connector, with every matrix in Java arrays: both call the same routines of the same libraries on the same
 * values, and the Java code between the calls does the same arithmetic in the same order. Runs where both load.
 */
class ASHTrainingBackendsTest {
    private static final int COUNT = 3000;

    @Test
    void itqTrainingWithOneLandmarkIsBitIdentical() {
        var backends = backendsOrSkip();
        for (int[] shape : new int[][] {{64, 32, 2}, {48, 48, 1}, {96, 40, 4}}) {
            int dimensions = shape[0], projected = shape[1], bits = shape[2];
            var values = values(dimensions, 11);
            var expected = singleLandmark(backends[0], values, dimensions, projected, bits);
            var actual = singleLandmark(backends[1], values, dimensions, projected, bits);
            assertSameTransform(expected, actual, "D=" + dimensions + " d=" + projected + " bits=" + bits);
        }
    }

    @Test
    void itqTrainingWithSeveralLandmarksIsBitIdentical() {
        var backends = backendsOrSkip();
        int dimensions = 40, projected = 24, bits = 2;
        var values = values(dimensions, 12);
        VectorFloat<?>[] points = new VectorFloat<?>[values.size()];
        for (int i = 0; i < points.length; i++) points[i] = values.getVector(i);
        VectorFloat<?>[] landmarks = {points[0].copy(), points[1].copy(), points[2].copy()};
        AsymmetricHashing.StiefelTransform[] transforms = new AsymmetricHashing.StiefelTransform[2];
        for (int b = 0; b < 2; b++) {
            var rng = new Random(AsymmetricHashing.TRAINING_SEED);
            var training = ASHTraining.prepareTrainingData(backends[b], points, landmarks, dimensions, rng);
            transforms[b] = ASHTraining.runItqTrainer(training, projected, bits, rng, AsymmetricHashing.TRAINING_ITERS);
        }
        assertSameTransform(transforms[0], transforms[1], "three landmarks");
    }

    @Test
    void randomTransformIsBitIdentical() {
        var backends = backendsOrSkip();
        var expected = ASHTraining.runWithoutTraining(backends[0], 64, 32, new Random(AsymmetricHashing.TRAINING_SEED));
        var actual = ASHTraining.runWithoutTraining(backends[1], 64, 32, new Random(AsymmetricHashing.TRAINING_SEED));
        assertSameTransform(expected, actual, "random");
    }

    /** Training as AsymmetricHashing.initialize does it with one landmark. */
    private static AsymmetricHashing.StiefelTransform singleLandmark(LinearAlgebra linearAlgebra,
                                                                    ListRandomAccessVectorValues values,
                                                                    int dimensions, int projected, int bits) {
        var rng = new Random(AsymmetricHashing.TRAINING_SEED);
        var prepared = ASHTraining.prepareSingleLandmarkTraining(linearAlgebra, values, dimensions, rng, true);
        return ASHTraining.runItqTrainer(prepared.trainingData, projected, bits, rng, AsymmetricHashing.TRAINING_ITERS);
    }

    /** netlib's connector, then FFM; skips the test unless both load. */
    private static LinearAlgebra[] backendsOrSkip() {
        LinearAlgebra connector;
        try {
            connector = LinearAlgebra.netlib(NativeBLAS.getInstance(), NativeLAPACK.getInstance());
        } catch (Throwable e) {
            assumeTrue(false, "netlib's connector does not load here: " + e);
            return null;
        }
        var ffm = NativeLinearAlgebra.create();
        assumeTrue(ffm instanceof NativeLinearAlgebra, "No system BLAS and LAPACK for FFM");
        return new LinearAlgebra[] {connector, ffm};
    }

    private static void assertSameTransform(AsymmetricHashing.StiefelTransform expected,
                                            AsymmetricHashing.StiefelTransform actual, String where) {
        assertEquals(expected.AData.length, actual.AData.length, where);
        for (int r = 0; r < expected.AData.length; r++) {
            assertArrayEquals(expected.AData[r], actual.AData[r], where + ", row " + r);
        }
    }

    private static ListRandomAccessVectorValues values(int dimensions, long seed) {
        var types = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(seed);
        List<VectorFloat<?>> vectors = new ArrayList<>(COUNT);
        for (int i = 0; i < COUNT; i++) {
            var vector = types.createFloatVector(dimensions);
            // Anisotropic, so PCA and ITQ have structure to find.
            for (int d = 0; d < dimensions; d++) vector.set(d, (float) (random.nextGaussian() * (1 + d % 7)));
            vectors.add(vector);
        }
        return new ListRandomAccessVectorValues(vectors, dimensions);
    }
}
