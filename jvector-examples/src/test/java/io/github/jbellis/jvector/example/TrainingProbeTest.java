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

package io.github.jbellis.jvector.example;

import io.github.jbellis.jvector.example.util.CompressorParameters;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import org.junit.Test;


import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * {@link TrainingProbe}'s extrapolation against training measured directly: from 2,048 and 4,096 vectors out to
 * 8,192, against a probe that measures 8,192 itself.
 */
public class TrainingProbeTest {
    private static final int DIMENSION = 512;
    private static final int TARGET = 8192;
    private static final VectorSimilarityFunction SIMILARITY = VectorSimilarityFunction.DOT_PRODUCT;
    /** Peak sampling between collections is noisy; extrapolation must land within this fraction. */
    private static final double TOLERANCE = 0.25;

    @Test
    public void pqExtrapolationMatchesMeasuredTraining() {
        assertExtrapolates(new CompressorParameters.PQParameters(64, 256, false, -1f));
    }

    @Test
    public void ashExtrapolationMatchesMeasuredTraining() {
        // ASH samples min(n, 20 * dimension) = 8,192 of 8,192 vectors here, so no cap applies
        assertExtrapolates(new CompressorParameters.ASHParameters(AsymmetricHashing.ITQ,
                AsymmetricHashing.HEADER_BITS + 2 * 128, 1, 2));
    }

    @Test
    public void noTrainingForUncompressedSearch() {
        assertEquals(0, new TrainingProbe(DIMENSION, SIMILARITY).trainingBytes(CompressorParameters.NONE, 1_000_000));
    }

    private static void assertExtrapolates(CompressorParameters params) {
        long extrapolated = new TrainingProbe(DIMENSION, SIMILARITY, TARGET / 2).trainingBytes(params, TARGET);
        long measured = new TrainingProbe(DIMENSION, SIMILARITY, TARGET).trainingBytes(params, TARGET);
        System.out.printf("%s: extrapolated %,d, measured %,d (%+.1f%%)%n",
                params.getClass().getSimpleName(), extrapolated, measured, 100.0 * (extrapolated - measured) / measured);
        assertTrue(extrapolated + " vs " + measured, Math.abs(extrapolated - measured) <= TOLERANCE * measured);
    }
}
