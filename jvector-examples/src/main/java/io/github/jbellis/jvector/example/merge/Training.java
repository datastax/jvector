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

package io.github.jbellis.jvector.example.merge;

import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;
import java.util.Arrays;
import java.util.stream.IntStream;

/**
 * Phase 0, first step: what the merge fits to a sample of both graphs before it scans them. The sample's
 * full-precision vectors give the mean that AINT8 centers vectors on, are converted, and are dropped; the
 * {@link Clusters} are trained on the converted sample.
 */
final class Training {
    /** Vectors per sampled block: large enough that sampling reads the disk in long pieces, not vector by vector. */
    private static final int SAMPLE_BLOCK = 256;

    /** For EUCLIDEAN, whose rows carry what {@link Int8Rows} needs. */
    final AffineInt8Quantization quantization;
    final Clusters clusters;

    private Training(AffineInt8Quantization quantization, Clusters clusters) {
        this.quantization = quantization;
        this.clusters = clusters;
    }

    static Training train(MergeSources sources, VectorSimilarityFunction similarity, MergeOptions options, Workers workers) throws IOException {
        int n = Math.min(options.trainingVectors, sources.nodes);
        var vectors = sample(sources, n, workers);
        if (similarity != VectorSimilarityFunction.EUCLIDEAN) {
            for (var v : vectors) {
                if (Math.abs(VectorUtil.dotProduct(v, v) - 1) > 1e-2f) {
                    throw new IllegalArgumentException(similarity + " needs unit-length vectors");
                }
            }
        }
        var mean = AffineInt8Quantization.meanOf(new ListRandomAccessVectorValues(Arrays.asList(vectors), sources.dimension),
                                                 IntStream.range(0, n).toArray(), VectorSimilarityFunction.EUCLIDEAN);
        var quantization = new AffineInt8Quantization(sources.dimension, VectorSimilarityFunction.EUCLIDEAN, mean);
        int stride = Int8Rows.storedBytes(sources.dimension);
        var rows = new byte[(n + Clusters.BATCH - 1) / Clusters.BATCH][];
        workers.forEachBlock(0, n, Clusters.BATCH, w -> null, (none, from, to) -> {
            var batch = rows[from / Clusters.BATCH] = new byte[Clusters.BATCH * stride];
            for (int i = from; i < to; i++) {
                System.arraycopy(quantization.encode(vectors[i]).row, 0, batch, (i - from) * stride, stride);
                vectors[i] = null;
            }
        });
        return new Training(quantization, Clusters.train(rows, n, quantization, options.cells, 8, options.seed));
    }

    /** {@code n} full-precision vectors: blocks of consecutive ones, evenly spaced over both graphs. */
    private static VectorFloat<?>[] sample(MergeSources sources, int n, Workers workers) throws IOException {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var sample = new VectorFloat<?>[n];
        workers.forEachBlock(0, (n + SAMPLE_BLOCK - 1) / SAMPLE_BLOCK, 1, w -> sources.reader(), (reader, b, end) -> {
            int from = b * SAMPLE_BLOCK, count = Math.min(SAMPLE_BLOCK, n - from);
            int first = (int) ((long) from * sources.nodes / n);
            reader.window(count);
            for (int i = 0; i < count; i++) {
                sample[from + i] = vts.createFloatVector(sources.dimension);
                reader.vector(first + i, sample[from + i]);
            }
        });
        return sample;
    }
}
