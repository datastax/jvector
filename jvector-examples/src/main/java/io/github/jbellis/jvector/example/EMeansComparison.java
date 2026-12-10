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

import io.github.jbellis.jvector.example.util.SiftLoader;
import io.github.jbellis.jvector.quantization.EMeansClusterer;
import io.github.jbellis.jvector.quantization.KMeansPlusPlusClusterer;
import io.github.jbellis.jvector.quantization.MiniBatchKMeansClusterer;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import io.jhdf.HdfFile;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

/**
 * Compares e-means against the existing clusterers on training and held-out MSE and wall time.
 * <p>
 * Usage: {@code EMeansComparison <file.hdf5|file.fvecs> [mode=pq|full] [k] [subspaceDim] [subspaces] [nTrain] [reps]}
 * <ul>
 *   <li>pq (default): centers the data like PQ, splits it into subspaces of {@code subspaceDim} dimensions and
 *       clusters the first {@code subspaces} of them with k = 256.</li>
 *   <li>full: clusters full vectors, the regime the e-means paper tuned for.</li>
 * </ul>
 * Single-threaded per run, so timings compare like for like.
 */
public class EMeansComparison {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();

    private interface Method {
        VectorFloat<?> run(VectorFloat<?>[] points, int k, long seed);
    }

    public static void main(String[] args) throws Exception {
        String file = args[0];
        String mode = args.length > 1 ? args[1] : "pq";
        boolean pq = mode.equals("pq");
        int k = args.length > 2 ? Integer.parseInt(args[2]) : (pq ? 256 : 1024);
        int subspaceDim = args.length > 3 ? Integer.parseInt(args[3]) : 8;
        int subspaces = args.length > 4 ? Integer.parseInt(args[4]) : 4;
        int nTrain = args.length > 5 ? Integer.parseInt(args[5]) : 128_000;
        int reps = args.length > 6 ? Integer.parseInt(args[6]) : 3;

        List<float[]> all = load(file);
        int nTest = Math.min(20_000, all.size() / 5);
        nTrain = Math.min(nTrain, all.size() - nTest);
        java.util.Collections.shuffle(all, new Random(1));
        List<float[]> train = all.subList(0, nTrain);
        List<float[]> test = all.subList(nTrain, nTrain + nTest);
        int dim = train.get(0).length;

        // center on the training mean, as PQ does
        double[] mean = new double[dim];
        for (float[] v : train) for (int i = 0; i < dim; i++) mean[i] += v[i];
        for (int i = 0; i < dim; i++) mean[i] /= nTrain;

        List<int[]> slices = new ArrayList<>(); // {offset, length}
        if (pq) {
            for (int s = 0; s < subspaces && (s + 1) * subspaceDim <= dim; s++) slices.add(new int[]{s * subspaceDim, subspaceDim});
        } else {
            slices.add(new int[]{0, dim});
        }

        Map<String, Method> methods = new LinkedHashMap<>();
        methods.put("lloyd k++ 6 iters (PQ default)", (p, kk, seed) -> new KMeansPlusPlusClusterer(p, kk).cluster(6, 0));
        methods.put("lloyd k++ 25 iters", (p, kk, seed) -> new KMeansPlusPlusClusterer(p, kk).cluster(25, 0));
        methods.put("minibatch B=1024 3 epochs", (p, kk, seed) -> new MiniBatchKMeansClusterer(p, kk, 1024).cluster(3, 0));
        for (int epochs : new int[]{1, 2, 3, 5}) {
            methods.put("e-means " + epochs + " ep (cost revival)", (p, kk, seed) -> new EMeansClusterer(p, kk, epochs, seed).cluster());
        }
        for (int epochs : new int[]{3}) {
            methods.put("e-means " + epochs + " ep (mass revival)", (p, kk, seed) ->
                    new EMeansClusterer(p, kk, epochs, 0, Double.NaN, seed, false, EMeansClusterer.Revival.MASS).cluster());
            methods.put("e-means " + epochs + " ep k++ (cost)", (p, kk, seed) ->
                    new EMeansClusterer(p, kk, epochs, 0, Double.NaN, seed, true, EMeansClusterer.Revival.COST).cluster());
            methods.put("e-means " + epochs + " ep k++ (mass)", (p, kk, seed) ->
                    new EMeansClusterer(p, kk, epochs, 0, Double.NaN, seed, true, EMeansClusterer.Revival.MASS).cluster());
        }

        System.out.printf(Locale.ROOT, "%s: mode=%s n_train=%d n_test=%d dim=%d k=%d slices=%d reps=%d%n",
                          file, mode, nTrain, nTest, dim, k, slices.size(), reps);
        var first = slices.get(0);
        var probe = new EMeansClusterer(extract(train, mean, first), k, 3, 0);
        System.out.printf(Locale.ROOT, "e-means auto params at 3 epochs: batch=%d alpha0=%.4f%n", probe.getBatchSize(), probe.getAlpha0());

        // warm up the JIT on one slice
        var warm = extract(train, mean, first);
        for (var m : methods.values()) m.run(warm, k, 0);

        Map<String, double[]> totals = new LinkedHashMap<>(); // trainMse, testMse, millis
        for (var name : methods.keySet()) totals.put(name, new double[3]);
        for (int[] slice : slices) {
            var trainPts = extract(train, mean, slice);
            var testPts = extract(test, mean, slice);
            for (int r = 0; r < reps; r++) {
                for (var e : methods.entrySet()) {
                    long t0 = System.nanoTime();
                    var c = e.getValue().run(trainPts, k, 1000L + r);
                    long t1 = System.nanoTime();
                    var acc = totals.get(e.getKey());
                    acc[0] += EMeansClusterer.meanSquaredError(trainPts, c, k);
                    acc[1] += EMeansClusterer.meanSquaredError(testPts, c, k);
                    acc[2] += (t1 - t0) / 1e6;
                }
            }
        }

        int runs = slices.size() * reps;
        double[] base = totals.values().iterator().next();
        System.out.printf(Locale.ROOT, "%-34s %12s %8s %12s %8s %10s%n", "method", "train MSE", "vs base", "test MSE", "vs base", "ms/run");
        for (var e : totals.entrySet()) {
            double[] a = e.getValue();
            System.out.printf(Locale.ROOT, "%-34s %12.5g %+7.2f%% %12.5g %+7.2f%% %10.1f%n",
                              e.getKey(), a[0] / runs, 100 * (a[0] / base[0] - 1), a[1] / runs, 100 * (a[1] / base[1] - 1), a[2] / runs);
        }
    }

    private static VectorFloat<?>[] extract(List<float[]> vectors, double[] mean, int[] slice) {
        var out = new VectorFloat<?>[vectors.size()];
        for (int p = 0; p < out.length; p++) {
            float[] v = vectors.get(p);
            float[] s = new float[slice[1]];
            for (int i = 0; i < s.length; i++) s[i] = (float) (v[slice[0] + i] - mean[slice[0] + i]);
            out[p] = vts.createFloatVector(s);
        }
        return out;
    }

    private static List<float[]> load(String file) {
        if (file.endsWith(".fvecs")) {
            var list = new ArrayList<float[]>();
            for (var v : SiftLoader.readFvecs(file)) {
                float[] a = new float[v.length()];
                for (int i = 0; i < a.length; i++) a[i] = v.get(i);
                list.add(a);
            }
            return list;
        }
        try (var hdf = new HdfFile(Path.of(file))) {
            float[][] data = (float[][]) hdf.getDatasetByPath("train").getData();
            return new ArrayList<>(List.of(data));
        }
    }
}
