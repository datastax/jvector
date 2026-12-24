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

import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorUtilSupport;
import io.github.jbellis.jvector.vector.VectorizationProvider;

import java.util.Arrays;
import java.util.SplittableRandom;
import java.util.stream.IntStream;

/**
 * K cells that place similar nodes of both graphs close together: a node belongs to the cell of its nearest k-means
 * centroid, and nodes are sorted by cell, then graph, then id. The cells are numbered along a greedy nearest-neighbour
 * walk over the centroids, so cells that follow each other in the order are also close in space, and an interval holds
 * most of the cells near its nodes.
 * <p>
 * All of it is computed on AINT8 vectors. Every vector is compared with all K centroids, exactly, a batch of vectors with
 * a group of centroids at a time in one native call, which returns only the centroids nearer than each vector's
 * {@link Scratch#top}-th nearest so far.
 */
final class Clusters {
    /** Vectors per batch. */
    static final int BATCH = 64;
    private static final int GROUP = VectorUtilSupport.NEAREST_AFFINE_INT8_ROWS;

    /** The number of cells. */
    final int count;
    private final int dimension, stride;
    private final byte[] centroids; // as stored vectors, stride bytes each

    private Clusters(byte[][] centroids, int dimension) {
        count = centroids.length;
        this.dimension = dimension;
        stride = Int8Rows.storedBytes(dimension);
        this.centroids = new byte[Math.multiplyExact(count, stride)];
        for (int c = 0; c < count; c++) System.arraycopy(centroids[c], 0, this.centroids, c * stride, stride);
    }

    /** One thread's working space. */
    static final class Scratch {
        private final float[] best, bars = new float[BATCH], hitDistances = new float[BATCH * GROUP];
        private final int[] rows = new int[BATCH], hitCounts = new int[BATCH], hits = new int[BATCH * GROUP];
        /** The nearest cells of the last batch, {@link #top} per vector, nearest first; -1 beyond the number of cells. */
        final int[] cells;
        final int top;

        Scratch(int top) {
            this.top = top;
            best = new float[BATCH * top];
            cells = new int[BATCH * top];
        }
    }

    /** Leaves in the scratch the nearest cells of {@code n} vectors, at most {@link #BATCH}, stored in {@code vectors} from the {@code first}, {@code vectorStride} bytes apart. */
    void nearest(byte[] vectors, int vectorStride, int first, int n, Scratch s) {
        int top = s.top;
        Arrays.fill(s.best, 0, n * top, Float.MAX_VALUE);
        Arrays.fill(s.cells, 0, n * top, -1);
        for (int i = 0; i < n; i++) s.rows[i] = first + i;
        for (int from = 0; from < count; from += GROUP) {
            int size = Math.min(GROUP, count - from);
            for (int i = 0; i < n; i++) s.bars[i] = s.best[i * top + top - 1];
            VectorUtil.nearestAffineInt8(vectors, vectorStride, s.rows, n, centroids, stride, dimension, from, size,
                                         s.bars, s.hitCounts, s.hits, s.hitDistances);
            for (int i = 0; i < n; i++) {
                int start = i * top, last = start + top - 1;
                for (int h = i * size, end = h + s.hitCounts[i]; h < end; h++) {
                    float d = s.hitDistances[h];
                    if (d >= s.best[last]) continue;
                    int j = last;
                    for (; j > start && s.best[j - 1] > d; j--) {
                        s.best[j] = s.best[j - 1];
                        s.cells[j] = s.cells[j - 1];
                    }
                    s.best[j] = d;
                    s.cells[j] = s.hits[h];
                }
            }
        }
    }

    /** The sort key of a node; nodes with equal keys sort by id. */
    static long key(int cell, int graph) {
        return (long) cell << 32 | (long) graph << 31;
    }

    /** Twice the cell, plus 1 for the second graph. */
    static int cellAndGraph(long key) {
        return (int) (key >>> 31);
    }

    /** Copies centroid {@code cell} into a row. */
    void centroid(int cell, Int8Rows rows, int row) {
        rows.set(row, centroids, cell * stride);
    }

    /** @param sample {@code n} stored vectors, {@link #BATCH} to an element */
    static Clusters train(byte[][] sample, int n, AffineInt8Quantization quantization, int cells, int iterations, long seed) {
        int dimension = quantization.dimension(), k = Math.min(cells, n);
        float[] mean = new float[dimension];
        var meanVector = quantization.mean();
        for (int d = 0; d < dimension; d++) mean[d] = meanVector.get(d);
        var rng = new SplittableRandom(seed);
        // Start from distinct sample points: a partial Fisher-Yates shuffle.
        int[] perm = IntStream.range(0, n).toArray();
        var centroids = new byte[k][];
        for (int i = 0; i < k; i++) {
            int j = i + rng.nextInt(n - i), t = perm[i];
            perm[i] = perm[j];
            perm[j] = t;
            centroids[i] = meanOf(sample, perm, i, i + 1, mean, quantization);
        }
        int[] cell = new int[n];
        for (int it = 0; it < iterations; it++) {
            var current = new Clusters(centroids, dimension);
            IntStream.range(0, sample.length).parallel().forEach(b -> {
                var s = new Scratch(1);
                int size = Math.min(BATCH, n - b * BATCH);
                current.nearest(sample[b], current.stride, 0, size, s);
                System.arraycopy(s.cells, 0, cell, b * BATCH, size);
            });
            // The sample points grouped by cell; cell c's are at [starts[c], starts[c + 1]).
            int[] starts = new int[k + 1], members = new int[n];
            for (int c : cell) starts[c + 1]++;
            for (int c = 0; c < k; c++) starts[c + 1] += starts[c];
            int[] at = starts.clone();
            for (int i = 0; i < n; i++) members[at[cell[i]]++] = i;
            IntStream.range(0, k).parallel().filter(c -> starts[c] < starts[c + 1]).forEach(c ->
                    centroids[c] = meanOf(sample, members, starts[c], starts[c + 1], mean, quantization));
            for (int c = 0; c < k; c++) { // restart an empty cell at a random point
                if (starts[c] < starts[c + 1]) continue;
                int[] point = {rng.nextInt(n)};
                centroids[c] = meanOf(sample, point, 0, 1, mean, quantization);
            }
        }
        return new Clusters(walk(centroids, dimension), dimension);
    }

    /** The mean of the sample points {@code members[from, to)}, as an AINT8 vector. */
    private static byte[] meanOf(byte[][] sample, int[] members, int from, int to, float[] mean, AffineInt8Quantization quantization) {
        float[] sum = new float[mean.length];
        int stride = Int8Rows.storedBytes(sum.length);
        for (int m = from; m < to; m++) Int8Rows.addTo(sample[members[m] / BATCH], members[m] % BATCH * stride, sum.length, sum);
        for (int d = 0; d < sum.length; d++) sum[d] = sum[d] / (to - from) + mean[d]; // rows are centered on the mean
        return quantization.encode(VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(sum)).row;
    }

    private static byte[][] walk(byte[][] centroids, int dimension) {
        int k = centroids.length, at = 0;
        var rows = new Int8Rows(k, dimension);
        for (int c = 0; c < k; c++) rows.set(c, centroids[c], 0);
        var ordered = new byte[k][];
        boolean[] used = new boolean[k];
        float[] distances = new float[k];
        int[] dots = new int[k];
        for (int i = 0; i < k; i++) {
            ordered[i] = centroids[at];
            used[at] = true;
            rows.distances(rows, at, k, dots, distances);
            float best = Float.MAX_VALUE;
            for (int c = 0; c < k; c++) {
                if (!used[c] && distances[c] < best) {
                    best = distances[c];
                    at = c;
                }
            }
        }
        return ordered;
    }
}
