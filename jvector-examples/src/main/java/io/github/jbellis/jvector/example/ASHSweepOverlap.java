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

import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.quantization.ASHSymmetricScorer;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * How well each ASH estimator's top-k over a candidate set matches the exact top-k: the gate for scoring the
 * compactor's cell sweep on codes. Rows are N vectors of a finished graph (a random sample, or one contiguous block
 * of a cell-ordered file, whose true neighbours are dense as a probed cell's are); probers are Q of those rows, each
 * excluded from its own candidates. Per bit width three estimators rank every row for every prober:
 * <ul>
 * <li>A: the exact query against ASH rows (the asymmetric kernel as the sweep uses it today);</li>
 * <li>B: the ASH-coded query against exact rows ({@link AsymmetricHashing#decodedDotProjected}), the roles swapped so
 *     the resident per-node state is a code, not a lookup table;</li>
 * <li>S: code against code (the symmetric scorer).</li>
 * </ul>
 * Reported per estimator: the overlap of its top-k with the exact top-k for k in 10, 32, 64; the share of the exact
 * top-k found within its top-2k; and for B the mean absolute score error in dot-product units.
 * <p>
 * Usage: {@code ASHSweepOverlap <graph> <rows> <probers> <seed> <random|block> <bits,bits>} (DOT_PRODUCT graphs);
 * {@code -Dthreads=N} sizes the pool.
 */
public class ASHSweepOverlap {
    static final int[] KS = {10, 32, 64};
    static final int KMAX = 2 * KS[KS.length - 1];

    public static void main(String[] a) throws Exception {
        Path graphPath = Path.of(a[0]);
        int n = Integer.parseInt(a[1]);
        int q = Integer.parseInt(a[2]);
        long seed = Long.parseLong(a[3]);
        boolean block = a[4].equals("block");
        int[] bitsList = Arrays.stream(a[5].split(",")).mapToInt(Integer::parseInt).toArray();
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        int threads = Integer.getInteger("threads", 8);
        var pool = new ForkJoinPool(threads);
        var sim = VectorSimilarityFunction.DOT_PRODUCT;

        long t0 = System.nanoTime();
        float[][] rows;
        int dim;
        try (var rs = ReaderSupplierFactory.open(graphPath)) {
            var graph = OnDiskGraphIndex.load(rs);
            int size = graph.size(0);
            dim = graph.getDimension();
            var rnd = new Random(seed);
            int[] ids = new int[n];
            if (block) {
                int start = rnd.nextInt(size - n);
                for (int i = 0; i < n; i++) ids[i] = start + i;
            } else {
                var seen = new HashSet<Integer>();
                for (int i = 0; i < n; i++) {
                    int id;
                    do id = rnd.nextInt(size); while (!seen.add(id));
                    ids[i] = id;
                }
                Arrays.sort(ids);
            }
            rows = new float[n][];
            final int d = dim;
            pool.submit(() -> IntStream.range(0, threads).parallel().forEach(t -> {
                try (var view = graph.getView()) {
                    VectorFloat<?> v = vts.createFloatVector(d);
                    for (int i = t; i < n; i += threads) {
                        view.getVectorInto(ids[i], v, 0);
                        float[] r = new float[d];
                        for (int k = 0; k < d; k++) r[k] = v.get(k);
                        rows[i] = r;
                    }
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            })).get();
            System.out.printf("rows: %d of %d (%s), dim %d, read in %d ms%n", n, size, block ? "contiguous block" : "random", dim,
                              (System.nanoTime() - t0) / 1_000_000);
        }
        final int d = dim;
        var rnd = new Random(seed + 1);
        int[] probers = new int[q];
        for (int i = 0; i < q; i++) probers[i] = rnd.nextInt(n);
        List<VectorFloat<?>> rowVecs = new ArrayList<>(n);
        for (float[] r : rows) rowVecs.add(vts.createFloatVector(r));

        t0 = System.nanoTime();
        int[][] exact = new int[q][];
        pool.submit(() -> IntStream.range(0, q).parallel().forEach(pi -> {
            int self = probers[pi];
            VectorFloat<?> qv = rowVecs.get(self);
            float[] sc = new float[n];
            for (int i = 0; i < n; i++) sc[i] = i == self ? Float.NEGATIVE_INFINITY : VectorUtil.dotProduct(qv, rowVecs.get(i));
            exact[pi] = topIds(sc, KMAX);
        })).get();
        System.out.printf("exact top-%d for %d probers in %d ms%n", KMAX, q, (System.nanoTime() - t0) / 1_000_000);
        System.out.printf("%-5s %-4s %-28s %-28s %s%n", "bits", "est", "overlap @10 @32 @64", "exact top-k within top-2k", "mean |err| (B)");

        for (int bits : bitsList) {
            t0 = System.nanoTime();
            int train = Math.min(128_000, n);   // the compactor's training sample
            var perm = new ArrayList<>(rowVecs);
            Collections.shuffle(perm, new Random(seed + 2));
            var ash = AsymmetricHashing.initialize(new ListRandomAccessVectorValues(perm.subList(0, train), d), sim, AsymmetricHashing.ITQ,
                                                   AsymmetricHashing.HEADER_BITS + bits * d, 1, bits, pool);
            ASHVectors codes = ash.encodeAll(new ListRandomAccessVectorValues(rowVecs, d), pool);
            int qd = ash.quantizedDim;
            // for B: every row rotated once (A r) and its landmark term <mu, r>
            float[][] rot = new float[n][];
            float[] muDot = new float[n];
            VectorFloat<?> mu = ash.landmarks[0];
            pool.submit(() -> IntStream.range(0, threads).parallel().forEach(t -> {
                int batch = 64;
                float[][] in = new float[batch][], out = new float[batch][];
                for (int from = t * batch; from < n; from += threads * batch) {
                    int cnt = Math.min(batch, n - from);
                    for (int k = 0; k < cnt; k++) {
                        in[k] = rows[from + k];
                        out[k] = new float[qd];
                    }
                    ash.stiefelTransform.projectBatch(in, out, cnt);
                    for (int k = 0; k < cnt; k++) {
                        rot[from + k] = out[k];
                        muDot[from + k] = VectorUtil.dotProduct(mu, rowVecs.get(from + k));
                    }
                }
            })).get();
            System.out.printf("-- %d-bit model trained on %d rows; %d rows encoded and rotated in %d ms (%d B per row)%n", bits, train, n,
                              (System.nanoTime() - t0) / 1_000_000, codes.ramBytesUsed() / n);

            String[] names = {"A", "B", "S"};
            int cells = 2 * KS.length;
            t0 = System.nanoTime();
            List<double[]> parts = pool.submit(() -> IntStream.range(0, q).parallel().mapToObj(pi -> {
                int self = probers[pi];
                VectorFloat<?> qv = rowVecs.get(self);
                double[] acc = new double[3 * cells + 1];
                float[] sc = new float[n];
                var qc = ash.encode(qv);
                var sym = new ASHSymmetricScorer(codes);
                for (int v = 0; v < 3; v++) {
                    if (v == 0) {
                        var sf = codes.scoreFunctionFor(qv, sim);
                        for (int i = 0; i < n; i++) sc[i] = sf.similarityTo(i);
                    } else if (v == 1) {
                        double err = 0;
                        int sampled = 0;
                        for (int i = 0; i < n; i++) {
                            sc[i] = muDot[i] + ash.decodedDotProjected(qc, rot[i]);
                            if ((i & 63) == 0) {
                                err += Math.abs(sc[i] - VectorUtil.dotProduct(qv, rowVecs.get(i)));
                                sampled++;
                            }
                        }
                        acc[3 * cells] = err / sampled;
                    } else {
                        var sf = sym.scoreFunctionFor(qc);
                        for (int i = 0; i < n; i++) sc[i] = sf.similarityTo(i);
                    }
                    sc[self] = Float.NEGATIVE_INFINITY;
                    int[] top = topIds(sc, KMAX);
                    for (int ki = 0; ki < KS.length; ki++) {
                        int k = KS[ki];
                        var ex = new HashSet<Integer>();
                        for (int i = 0; i < k; i++) ex.add(exact[pi][i]);
                        int overlap = 0, within = 0;
                        for (int i = 0; i < 2 * k; i++) {
                            if (!ex.contains(top[i])) continue;
                            within++;
                            if (i < k) overlap++;
                        }
                        acc[v * cells + 2 * ki] = overlap / (double) k;
                        acc[v * cells + 2 * ki + 1] = within / (double) k;
                    }
                }
                return acc;
            }).collect(Collectors.toList())).get();
            double[] mean = new double[3 * cells + 1];
            for (double[] acc : parts) for (int i = 0; i < mean.length; i++) mean[i] += acc[i] / q;
            for (int v = 0; v < 3; v++) {
                System.out.printf("%-5d %-4s %6.4f %6.4f %6.4f         %6.4f %6.4f %6.4f         %s%n", bits, names[v],
                                  mean[v * cells], mean[v * cells + 2], mean[v * cells + 4],
                                  mean[v * cells + 1], mean[v * cells + 3], mean[v * cells + 5],
                                  v == 1 ? String.format("%.5f", mean[3 * cells]) : "");
            }
            System.out.printf("   (scored in %d ms)%n", (System.nanoTime() - t0) / 1_000_000);
        }
        pool.shutdown();
    }

    /** Ids of the k largest scores, descending. */
    static int[] topIds(float[] sc, int k) {
        float[] best = new float[k];
        int[] id = new int[k];
        Arrays.fill(best, Float.NEGATIVE_INFINITY);
        Arrays.fill(id, -1);
        for (int i = 0; i < sc.length; i++) {
            float s = sc[i];
            if (s <= best[k - 1]) continue;
            int j = k - 1;
            while (j > 0 && best[j - 1] < s) {
                best[j] = best[j - 1];
                id[j] = id[j - 1];
                j--;
            }
            best[j] = s;
            id[j] = i;
        }
        return id;
    }
}
