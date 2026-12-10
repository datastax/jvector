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

import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.jhdf.HdfFile;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.PriorityQueue;
import java.util.concurrent.ForkJoinPool;
import java.util.stream.IntStream;

import static io.github.jbellis.jvector.quantization.KMeansPlusPlusClusterer.UNWEIGHTED;

/**
 * Brute-force PQ recall with Lloyd vs e-means codebooks, switched by {@link ProductQuantization#CLUSTERER_PROPERTY}.
 * Recall@10 is measured within the top R PQ candidates (as if reranking R = 10 x overquery), against exact
 * neighbors computed here. Isolates the codebook change from graph construction noise.
 * <p>
 * Usage: PQClustererRecall file.hdf5 [dimsPerSubspace=8] [queries=1000] [reps=2] [euclidean|dot|cosine]
 */
public class PQClustererRecall {
    private static final int[] RERANK = {10, 20, 50, 100};

    public static void main(String[] args) throws Exception {
        String file = args[0];
        int dimsPerSubspace = args.length > 1 ? Integer.parseInt(args[1]) : 8;
        int nQueries = args.length > 2 ? Integer.parseInt(args[2]) : 1000;
        int reps = args.length > 3 ? Integer.parseInt(args[3]) : 2;
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();

        float[][] base, queries;
        String distance;
        try (var hdf = new HdfFile(Path.of(file))) {
            base = (float[][]) hdf.getDatasetByPath("train").getData();
            queries = (float[][]) hdf.getDatasetByPath("test").getData();
            var attr = hdf.getAttribute("distance");
            distance = args.length > 4 ? args[4] : attr == null ? "euclidean" : attr.getData().toString();
        }
        var vsf = distance.toLowerCase(Locale.ROOT).startsWith("euclid") ? VectorSimilarityFunction.EUCLIDEAN
                : distance.toLowerCase(Locale.ROOT).startsWith("dot") ? VectorSimilarityFunction.DOT_PRODUCT
                : VectorSimilarityFunction.COSINE;
        int dim = base[0].length;
        int M = dim / dimsPerSubspace;
        nQueries = Math.min(nQueries, queries.length);
        List<VectorFloat<?>> baseVecs = new ArrayList<>(base.length);
        for (float[] v : base) baseVecs.add(vts.createFloatVector(v));
        VectorFloat<?>[] qVecs = new VectorFloat<?>[nQueries];
        for (int i = 0; i < nQueries; i++) qVecs[i] = vts.createFloatVector(queries[i]);
        var ravv = new ListRandomAccessVectorValues(baseVecs, dim);
        boolean center = vsf == VectorSimilarityFunction.EUCLIDEAN;

        System.out.printf(Locale.ROOT, "%s: n=%d queries=%d dim=%d M=%d (%d dims/subspace) sim=%s center=%b%n",
                Path.of(file).getFileName(), base.length, nQueries, dim, M, dimsPerSubspace, vsf, center);

        long t0 = System.nanoTime();
        int[][] truth = IntStream.range(0, nQueries).parallel()
                .mapToObj(q -> topK(i -> vsf.compare(qVecs[q], baseVecs.get(i)), base.length, 10))
                .toArray(int[][]::new);
        System.out.printf(Locale.ROOT, "exact ground truth in %.1f s%n", (System.nanoTime() - t0) / 1e9);

        StringBuilder header = new StringBuilder(String.format(Locale.ROOT, "%-10s %4s %9s", "clusterer", "rep", "train s"));
        for (int r : RERANK) header.append(String.format(Locale.ROOT, " %9s", "R@10/" + r));
        System.out.println(header);

        String old = System.getProperty(ProductQuantization.CLUSTERER_PROPERTY);
        try {
            for (int rep = 0; rep < reps; rep++) {
                for (String clusterer : new String[]{"kmeans", "emeans"}) {
                    System.setProperty(ProductQuantization.CLUSTERER_PROPERTY, clusterer);
                    long start = System.nanoTime();
                    var pq = ProductQuantization.compute(ravv, M, 256, center, UNWEIGHTED);
                    double trainSeconds = (System.nanoTime() - start) / 1e9;
                    var codes = PQVectors.encodeAndBuild(pq, ravv.size(), ravv, ForkJoinPool.commonPool());

                    double[] hits = new double[RERANK.length];
                    int maxR = RERANK[RERANK.length - 1];
                    int[][] approx = IntStream.range(0, nQueries).parallel().mapToObj(q -> {
                        var sf = codes.precomputedScoreFunctionFor(qVecs[q], vsf);
                        return topK(sf::similarityTo, base.length, maxR);
                    }).toArray(int[][]::new);
                    for (int q = 0; q < nQueries; q++) {
                        for (int ri = 0; ri < RERANK.length; ri++) {
                            hits[ri] += overlap(truth[q], approx[q], RERANK[ri]);
                        }
                    }
                    StringBuilder line = new StringBuilder(String.format(Locale.ROOT, "%-10s %4d %9.2f", clusterer, rep, trainSeconds));
                    for (double h : hits) line.append(String.format(Locale.ROOT, " %9.4f", h / (10.0 * nQueries)));
                    System.out.println(line);
                }
            }
        } finally {
            if (old == null) System.clearProperty(ProductQuantization.CLUSTERER_PROPERTY);
            else System.setProperty(ProductQuantization.CLUSTERER_PROPERTY, old);
        }
    }

    private interface Scorer {
        float score(int i);
    }

    /** Ordinals of the k highest scores, best first. */
    private static int[] topK(Scorer scorer, int n, int k) {
        var heap = new PriorityQueue<long[]>((a, b) -> Float.compare(Float.intBitsToFloat((int) a[0]), Float.intBitsToFloat((int) b[0])));
        float floor = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            float s = scorer.score(i);
            if (heap.size() < k) {
                heap.add(new long[]{Float.floatToIntBits(s), i});
                if (heap.size() == k) floor = Float.intBitsToFloat((int) heap.peek()[0]);
            } else if (s > floor) {
                heap.poll();
                heap.add(new long[]{Float.floatToIntBits(s), i});
                floor = Float.intBitsToFloat((int) heap.peek()[0]);
            }
        }
        int[] out = new int[heap.size()];
        for (int i = out.length - 1; i >= 0; i--) out[i] = (int) heap.poll()[1];
        return out;
    }

    private static int overlap(int[] truth, int[] approx, int r) {
        int hits = 0;
        for (int t : truth) {
            for (int j = 0; j < r && j < approx.length; j++) {
                if (approx[j] == t) { hits++; break; }
            }
        }
        return hits;
    }
}
