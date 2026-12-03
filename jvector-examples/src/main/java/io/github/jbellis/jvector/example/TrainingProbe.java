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

import io.github.jbellis.jvector.example.benchmarks.datasets.DataSet;
import io.github.jbellis.jvector.example.benchmarks.datasets.SimpleDataSet;
import io.github.jbellis.jvector.example.util.CompressorParameters;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Measures the heap a model's training needs beyond its source vectors.
 *
 * <p>Training holds short-lived state (sampled copies of the vectors, per-subspace clustering buffers, ITQ
 * matrices) that is gone when it returns, so it is measured while training runs: a monitor thread forces full
 * collections and records the largest live heap, while training repeats long enough for the collections to land
 * throughout a run. Sampling can miss a spike between collections, so the result is a slight underestimate.</p>
 *
 * <p>The state grows with the number of vectors trained on, which each algorithm caps (see
 * {@link CompressorParameters#trainingVectorCount}). Up to {@value #MAX_MEASURED} vectors, training is measured
 * at that size directly. Above it, training is measured at {@value #MAX_MEASURED} and half that and extrapolated
 * linearly. Both points are powers of two on purpose: ASH's memory rises in steps at powers of two, where the
 * native LAPACK SVD asks for a larger workspace, so the line through them bounds the steps from above. Below
 * about 1,000 vectors training uses less memory per vector, so smaller points would underestimate.</p>
 */
final class TrainingProbe {
    static final int MAX_MEASURED = 4096;
    private static final long MONITOR_INTERVAL_MS = 25;
    private static final int MIN_RUNS = 3;
    private static final long MIN_MEASURE_NANOS = 1_500_000_000L;

    private final int maxMeasured;
    private final int dimension;
    private final VectorSimilarityFunction similarity;
    private List<VectorFloat<?>> vectors;
    private final Map<String, Long> peaks = new HashMap<>();

    TrainingProbe(int dimension, VectorSimilarityFunction similarity) {
        this(dimension, similarity, MAX_MEASURED);
    }

    /** As above, measuring directly up to {@code maxMeasured} vectors, a power of two. */
    TrainingProbe(int dimension, VectorSimilarityFunction similarity, int maxMeasured) {
        this.maxMeasured = maxMeasured;
        this.dimension = dimension;
        this.similarity = similarity;
    }

    /** Peak heap of training {@code params} on a base set of {@code count} vectors, excluding the vectors. */
    long trainingBytes(CompressorParameters params, int count) {
        int trained = params.trainingVectorCount(count, dimension);
        if (trained == 0) return 0;
        var sample = params.forSample();
        if (trained <= maxMeasured) return peak(sample, trained);
        int large = maxMeasured, small = large / 2;
        long atSmall = peak(sample, small), atLarge = peak(sample, large);
        long perVector = Math.max(0, (atLarge - atSmall) / (large - small));
        return atLarge + perVector * (trained - large);
    }

    /** Random vectors of the real dimension: training memory depends on shape, not values. */
    private List<VectorFloat<?>> vectors() {
        if (vectors == null) {
            var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
            var random = new Random(17);
            vectors = new ArrayList<>(maxMeasured);
            for (int i = 0; i < maxMeasured; i++) {
                var v = vts.createFloatVector(dimension);
                for (int d = 0; d < dimension; d++) v.set(d, (float) random.nextGaussian());
                vectors.add(v);
            }
        }
        return vectors;
    }

    /** Largest live heap while training on the first {@code n} vectors, above the heap before it started. */
    private long peak(CompressorParameters params, int n) {
        var all = vectors();
        DataSet data = new SimpleDataSet("training-probe", similarity, all.subList(0, n),
                List.of(all.get(0)), List.of(List.of(0)));
        String key = (params.supportsCaching() ? params.idStringFor(data) : params.getClass().getName()) + "@" + n;
        var cached = peaks.get(key);
        if (cached != null) return cached;
        // a first run loads classes and native libraries, which stay on the heap
        params.computeCompressor(data);
        long before = ScratchProbe.retainedHeap();
        var memory = ManagementFactory.getMemoryMXBean();
        var running = new AtomicBoolean(true);
        var max = new AtomicLong(before);
        var monitor = new Thread(() -> {
            // spaced out, so the collections leave training most of the time
            while (running.get()) {
                System.gc();
                max.accumulateAndGet(memory.getHeapMemoryUsage().getUsed(), Math::max);
                try {
                    Thread.sleep(MONITOR_INTERVAL_MS);
                } catch (InterruptedException e) {
                    return;
                }
            }
        });
        monitor.setDaemon(true);
        monitor.start();
        // Repeated runs let collections land at many points of a run, including short ones, so the largest
        // sample approaches the peak.
        Object model;
        int runs = 0;
        long start = System.nanoTime();
        do {
            model = params.computeCompressor(data);
            runs++;
        } while (runs < MIN_RUNS || System.nanoTime() - start < MIN_MEASURE_NANOS);
        running.set(false);
        try {
            monitor.join();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        // the finished model is still reachable, so the peak is at least what training leaves behind
        max.accumulateAndGet(ScratchProbe.retainedHeap(), Math::max);
        if (model == null) throw new IllegalStateException();
        long bytes = max.get() - before;
        peaks.put(key, bytes);
        return bytes;
    }
}
