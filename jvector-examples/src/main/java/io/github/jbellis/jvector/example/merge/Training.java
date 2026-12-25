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

import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;

/**
 * Phase 0, first step: what the merge fits to a sample of both graphs before it scans them. The {@link WorkingCodes}
 * are fitted to the sample's full-precision vectors, which are then read again and coded; the {@link Clusters} are
 * trained on the coded sample. Only a block of full-precision vectors per thread is ever in memory.
 */
final class Training {
    final WorkingCodes codes;
    final Clusters clusters;

    private Training(WorkingCodes codes, Clusters clusters) {
        this.codes = codes;
        this.clusters = clusters;
    }

    static Training train(MergeSources sources, VectorSimilarityFunction similarity, MergeOptions options, Workers workers) throws IOException {
        var sample = new SourceSample(sources, options.trainingVectors(sources.nodes), workers);
        var codes = options.working.fit(sample);
        int n = sample.size(), stride = codes.bytes();
        var coded = new byte[(n + Clusters.BATCH - 1) / Clusters.BATCH][];
        sample.scan((first, vectors, count) -> { // a block is a whole number of batches
            for (int i = 0; i < count; i++) {
                if (similarity != VectorSimilarityFunction.EUCLIDEAN && Math.abs(VectorUtil.dotProduct(vectors[i], vectors[i]) - 1) > 1e-2f) {
                    throw new IllegalArgumentException(similarity + " needs unit-length vectors");
                }
                int at = first + i, batch = at / Clusters.BATCH;
                if (at % Clusters.BATCH == 0) coded[batch] = new byte[Clusters.BATCH * stride];
                codes.encode(vectors[i], coded[batch], at % Clusters.BATCH * stride);
            }
        });
        return new Training(codes, Clusters.train(coded, n, codes, sources.dimension, options.cells(sources.nodes), 8, options.seed));
    }

    /** What training holds at most, the open graphs aside. */
    static long bytes(MemoryPlan.Graphs g, MergeOptions o) {
        long n = o.trainingVectors(g.nodes), k = o.cells(g.nodes), code = o.working.bytes(g.dimension);
        long reading = WorkingCodes.Sample.BLOCK * (g.windowBytes + (long) g.dimension * Float.BYTES) * o.scanThreads;
        // The coded sample; per vector its cell, its place in the shuffle and its place in its cell; and the centroids:
        // the old, the new, and those gathered to be put in order.
        return reading + o.working.fitBytes(g.dimension, (int) n) + n * (code + 3 * Integer.BYTES) + k * (3 * code + 64);
    }

    /** Blocks of consecutive vectors, evenly spaced over both graphs: large enough that sampling reads the disk in long pieces. */
    private static final class SourceSample implements WorkingCodes.Sample {
        private final MergeSources sources;
        private final int size;
        private final Workers workers;

        SourceSample(MergeSources sources, int size, Workers workers) {
            this.sources = sources;
            this.size = size;
            this.workers = workers;
        }

        @Override
        public int size() {
            return size;
        }

        @Override
        public int dimension() {
            return sources.dimension;
        }

        @Override
        public void scan(Consumer consumer) throws IOException {
            workers.forEachBlock(0, (size + BLOCK - 1) / BLOCK, 1, w -> new Scratch(), (s, b, end) -> {
                int from = b * BLOCK, count = Math.min(BLOCK, size - from);
                int first = (int) ((long) from * sources.nodes / size);
                s.reader.window(count);
                for (int i = 0; i < count; i++) s.reader.vector(first + i, s.vectors[i]);
                consumer.accept(from, s.vectors, count);
            });
        }

        private final class Scratch {
            final MergeSources.Reader reader = sources.reader();
            final VectorFloat<?>[] vectors = new VectorFloat<?>[BLOCK];

            Scratch() {
                var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
                for (int i = 0; i < BLOCK; i++) vectors[i] = vts.createFloatVector(sources.dimension);
            }
        }
    }
}
