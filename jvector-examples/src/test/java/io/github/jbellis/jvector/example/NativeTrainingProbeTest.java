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
import org.junit.Assume;
import org.junit.Test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class NativeTrainingProbeTest {
    private static final VectorSimilarityFunction SIMILARITY = VectorSimilarityFunction.DOT_PRODUCT;
    private static final CompressorParameters.ASHParameters ASH =
            new CompressorParameters.ASHParameters(AsymmetricHashing.ITQ, AsymmetricHashing.HEADER_BITS + 2 * 128, 1, 2);

    /** PQ trains in Java, without native libraries. */
    @Test
    public void pqUsesNoNativeMemory() {
        assertEquals(0, new NativeTrainingProbe().nativeTrainingBytes(
                new CompressorParameters.PQParameters(64, 256, false, -1f), 1_000_000, 512, SIMILARITY));
    }

    /** Without a native library, ASH training uses no native memory either, and the child JVM is not started. */
    @Test
    public void pureJavaBlasUsesNoNativeMemory() {
        Assume.assumeFalse(NativeTrainingProbe.usesNativeLibrary());
        assertEquals(0, new NativeTrainingProbe().nativeTrainingBytes(ASH, 1_000_000, 512, SIMILARITY));
    }

    /**
     * The child's measurement with pure-Java BLAS and no native provider, which use no native memory, shows only
     * what the JVM's transient arenas add: it must stay under the floor the estimate documents. That floor depends
     * on the machine (20-33 MB on small Linux and macOS machines, 60-68 MB on a 64-CPU AVX-512 runner), so this
     * calibration check runs only with {@code -Djvector.test.nativeTrainingFloor=true}.
     */
    @Test
    public void measurementFloorWithPureJavaBlas() {
        Assume.assumeTrue(Boolean.getBoolean("jvector.test.nativeTrainingFloor"));
        Assume.assumeFalse(NativeTrainingProbe.usesNativeLibrary());
        Assume.assumeTrue(NativeTrainingProbe.canMeasure());
        long bytes = NativeTrainingProbe.measure(ASH, 4096, 512, SIMILARITY);
        System.out.printf("native training with pure-Java BLAS: %,d bytes%n", bytes);
        assertTrue(bytes + " bytes", bytes < 80L << 20);
    }
}
