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

import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.quantization.BQVectors;
import io.github.jbellis.jvector.quantization.CompressedVectors;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Reads every fixture in a directory written by {@code GenerateLegacyFixtures} with whichever jvector is on the
 * classpath, the way Cassandra reads its indexes, and checks it against the fixture's own record of its graph and
 * vectors: the graph node by node, the vectors, the sidecars, and search recall with each scoring the index supports,
 * built from the searcher's own view as Cassandra builds it (4.0.0-rc.8-hf1's fused PQ scores only through that view).
 * It uses only API that 4.0.0-rc.8-hf1 shares with the current release, so it runs against either: against the old
 * release, on files the current one wrote, it checks that a node rolled back, or still on the old release in a
 * rolling upgrade, reads what the new release writes. See README.md. Exits 1 if any check fails.
 */
public class ReadLegacyFixtures {
    static final int SIDECAR_PREFIX = 8;
    static final int TOP_K = 10;
    static final int RERANK_K = 40;
    static int failures = 0;

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : ".");
        for (String line : Files.readAllLines(dir.resolve("manifest.txt"))) {
            if (line.isBlank()) continue;
            String[] f = line.split(" ");
            String name = f[0];
            int version = Integer.parseInt(f[1]);
            var vsf = VectorSimilarityFunction.valueOf(f[2]);
            long offset = Long.parseLong(f[3]);
            String sidecar = f[4];
            var features = new HashSet<FeatureId>();
            for (String id : f[5].split(",")) features.add(FeatureId.valueOf(id));
            try {
                read(dir, name, version, vsf, offset, sidecar, features);
            } catch (Throwable t) {
                fail(name, "threw " + t);
                t.printStackTrace(System.out);
            }
        }
        System.out.println(failures == 0 ? "ALL PASSED" : failures + " FAILURES");
        System.exit(failures == 0 ? 0 : 1);
    }

    static void read(Path dir, String name, int version, VectorSimilarityFunction vsf, long offset, String sidecar,
                     java.util.Set<FeatureId> features) throws Exception {
        var vectors = readVectors(dir.resolve(name + ".vectors"));
        var queries = queries(name.hashCode(), vectors.values().iterator().next().length(), vsf);
        // Cassandra opens its indexes with the header, not the footer (CassandraDiskAnn); the default loads both.
        for (boolean useFooter : new boolean[]{false, true}) {
            String what = name + (useFooter ? " (footer)" : " (header)");
            try (var rs = ReaderSupplierFactory.open(dir.resolve(name + ".graph"))) {
                var index = OnDiskGraphIndex.load(rs, offset, useFooter);
                check(what, index.getFeatureSet().equals(features), "features " + index.getFeatureSet());
                checkAdjacency(what, index, dir.resolve(name + ".adjacency"));
                try (var view = (OnDiskGraphIndex.View) index.getView()) {
                    boolean fullPrecision = features.contains(FeatureId.INLINE_VECTORS)
                            || features.contains(FeatureId.SEPARATED_VECTORS);
                    if (fullPrecision) {
                        int wrong = 0;
                        for (var e : vectors.entrySet()) {
                            if (!e.getValue().equals(view.getVector(e.getKey()))) wrong++;
                        }
                        check(what, wrong == 0, wrong + " vectors differ");
                        recall(what + " exact", index, vectors, queries, vsf,
                                (v, q) -> DefaultSearchScoreProvider.exact(q, vsf, v), 0.9);
                    }
                    recall(what + " reranker", index, vectors, queries, vsf,
                            (v, q) -> new DefaultSearchScoreProvider(v.rerankerFor(q, vsf)), 0.9);
                    if (features.contains(FeatureId.FUSED_PQ)) {
                        recall(what + " fused PQ", index, vectors, queries, vsf,
                                (v, q) -> new DefaultSearchScoreProvider(v.approximateScoreFunctionFor(q, vsf),
                                        v.rerankerFor(q, vsf)), 0.8);
                    }
                    if (!sidecar.equals("-")) {
                        try (var srs = ReaderSupplierFactory.open(dir.resolve(name + "." + sidecar));
                             var reader = srs.get()) {
                            if (sidecar.equals("pqcodebook")) {
                                reader.seek(SIDECAR_PREFIX);
                                var pq = ProductQuantization.load(reader);
                                var fused = ((FusedPQ) index.getFeatures().get(FeatureId.FUSED_PQ)).getPQ();
                                check(what, pq.equals(fused), "PQ codebook differs from the fused PQ");
                            } else {
                                CompressedVectors cv = sidecar.equals("pq") ? PQVectors.load(reader, SIDECAR_PREFIX)
                                        : BQVectors.load(reader, SIDECAR_PREFIX);
                                check(what, cv.count() == index.size(0), "sidecar count " + cv.count());
                                recall(what + " " + sidecar, index, vectors, queries, vsf,
                                        (v, q) -> new DefaultSearchScoreProvider(cv.precomputedScoreFunctionFor(q, vsf),
                                                v.rerankerFor(q, vsf)), sidecar.equals("bq") ? 0.6 : 0.8);
                            }
                        }
                    }
                }
            }
        }
        System.out.println("checked " + name + " (version " + version + ")");
    }

    static void checkAdjacency(String what, OnDiskGraphIndex index, Path path) throws Exception {
        try (var in = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)));
             var view = index.getView()) {
            int maxLevel = in.readInt();
            int entryLevel = in.readInt();
            int entryNode = in.readInt();
            int idUpperBound = in.readInt();
            int dimension = in.readInt();
            check(what, index.getMaxLevel() == maxLevel, "max level " + index.getMaxLevel() + " != " + maxLevel);
            check(what, view.entryNode().level == entryLevel && view.entryNode().node == entryNode,
                    "entry node " + view.entryNode());
            check(what, index.getIdUpperBound() == idUpperBound, "id upper bound " + index.getIdUpperBound());
            check(what, index.getDimension() == dimension, "dimension " + index.getDimension());
            for (int level = 0; level <= maxLevel; level++) {
                int size = in.readInt();
                int degree = in.readInt();
                check(what, index.size(level) == size, "size of level " + level + ": " + index.size(level));
                check(what, index.getDegree(level) == degree, "degree of level " + level + ": " + index.getDegree(level));
                var nodes = new HashSet<Integer>();
                for (var it = index.getNodes(level); it.hasNext(); ) nodes.add(it.nextInt());
                int wrong = 0;
                for (int i = 0; i < size; i++) {
                    int node = in.readInt();
                    int count = in.readInt();
                    int[] expected = new int[count];
                    for (int j = 0; j < count; j++) expected[j] = in.readInt();
                    if (!nodes.remove(node)) {
                        wrong++;
                        continue;
                    }
                    var it = view.getNeighborsIterator(level, node);
                    int[] actual = new int[it.size()];
                    for (int j = 0; j < actual.length; j++) actual[j] = it.nextInt();
                    if (!Arrays.equals(expected, actual)) wrong++;
                }
                check(what, wrong == 0 && nodes.isEmpty(), "level " + level + ": " + wrong + " nodes differ, "
                        + nodes.size() + " unexpected");
            }
        }
    }

    static void recall(String what, OnDiskGraphIndex index, Map<Integer, VectorFloat<?>> vectors,
                       List<VectorFloat<?>> queries, VectorSimilarityFunction vsf,
                       java.util.function.BiFunction<OnDiskGraphIndex.View, VectorFloat<?>, SearchScoreProvider> scoring, double floor) throws IOException {
        double total = 0;
        try (var searcher = new GraphSearcher(index)) {
            for (var q : queries) {
                float[] scores = new float[vectors.size()];
                int i = 0;
                for (var v : vectors.values()) scores[i++] = vsf.compare(q, v);
                Arrays.sort(scores);
                float kth = scores[scores.length - TOP_K];
                var result = searcher.search(scoring.apply((OnDiskGraphIndex.View) searcher.getView(), q), TOP_K, RERANK_K, Float.NEGATIVE_INFINITY,
                        Float.NEGATIVE_INFINITY, Bits.ALL);
                int hits = 0;
                for (var ns : result.getNodes()) {
                    var v = vectors.get(ns.node);
                    if (v == null) {
                        fail(what, "result " + ns.node + " is not a node");
                        continue;
                    }
                    if (vsf.compare(q, v) >= kth) hits++;
                }
                total += (double) hits / TOP_K;
            }
        }
        double recall = total / queries.size();
        check(what, recall >= floor, "recall " + recall + " below " + floor);
    }

    static Map<Integer, VectorFloat<?>> readVectors(Path path) throws IOException {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        try (var in = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
            int count = in.readInt();
            int dimension = in.readInt();
            var vectors = new HashMap<Integer, VectorFloat<?>>();
            for (int n = 0; n < count; n++) {
                if (!in.readBoolean()) continue;
                var v = vts.createFloatVector(dimension);
                for (int d = 0; d < dimension; d++) v.set(d, in.readFloat());
                vectors.put(n, v);
            }
            return vectors;
        }
    }

    static List<VectorFloat<?>> queries(long seed, int dimension, VectorSimilarityFunction vsf) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var rnd = new Random(seed);
        var list = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < 20; i++) {
            var v = vts.createFloatVector(dimension);
            for (int d = 0; d < dimension; d++) v.set(d, rnd.nextFloat() * 2 - 1);
            if (vsf == VectorSimilarityFunction.DOT_PRODUCT) VectorUtil.l2normalize(v);
            list.add(v);
        }
        return list;
    }

    static void check(String what, boolean ok, String message) {
        if (!ok) fail(what, message);
    }

    static void fail(String what, String message) {
        failures++;
        System.out.println("FAIL " + what + ": " + message);
    }
}
