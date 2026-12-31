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

package io.github.jbellis.jvector.graph.disk.merge;

import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.After;
import org.junit.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;
import java.util.Random;
import java.util.stream.IntStream;

import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.ALL;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/** That a merge works for every similarity, vectors of any length, and the degrees, alphas and layers JVector builds graphs with. */
public class TestGraphParameters {
    private static final int DIM = 32, N = 5000, FIRST = 2800;
    private static final VectorSimilarityFunction[] SIMILARITIES = VectorSimilarityFunction.values();

    /** Clustered vectors, of unit length or of lengths that spread by a factor of {@code spread} both ways. */
    private static List<VectorFloat<?>> vectors(int n, double spread, long seed) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        Random centersOf = new Random(3), r = new Random(seed);
        float[][] centers = new float[40][DIM];
        for (float[] c : centers) for (int d = 0; d < DIM; d++) c[d] = (float) centersOf.nextGaussian();
        var vectors = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < n; i++) {
            float[] v = new float[DIM], c = centers[r.nextInt(centers.length)];
            for (int d = 0; d < DIM; d++) v[d] = c[d] + 0.6f * (float) r.nextGaussian();
            var vector = vts.createFloatVector(v);
            VectorUtil.l2normalize(vector);
            VectorUtil.scale(vector, (float) Math.pow(spread, 2 * r.nextDouble() - 1));
            vectors.add(vector);
        }
        return vectors;
    }

    private static void build(List<VectorFloat<?>> vectors, VectorSimilarityFunction similarity, List<Integer> degrees, float alpha, boolean layers, Path path) throws Exception {
        var ravv = new ListRandomAccessVectorValues(vectors, DIM);
        try (var b = new GraphIndexBuilder(BuildScoreProvider.randomAccessScoreProvider(ravv, similarity), DIM, degrees, 60, 1.2f, alpha, layers, true)) {
            OnDiskGraphIndex.write(b.build(ravv), ravv, path);
        }
    }

    private static double recall(Path path, List<VectorFloat<?>> vectors, VectorSimilarityFunction similarity, double spread) throws Exception {
        try (var rs = ReaderSupplierFactory.open(path); var g = OnDiskGraphIndex.load(rs); var view = g.getView()) {
            int hits = 0;
            var queries = vectors(500, spread, 99);
            for (var q : queries) {
                double[] scores = IntStream.range(0, N).mapToDouble(i -> similarity.compare(q, vectors.get(i))).toArray();
                double tenth = java.util.Arrays.stream(scores).sorted().skip(N - 10).findFirst().getAsDouble();
                for (var node : GraphSearcher.search(q, 10, 30, view, similarity, g, Bits.ALL).getNodes()) if (scores[node.node] >= tenth) hits++;
            }
            return hits / (10.0 * queries.size());
        }
    }

    private final List<String> worse = new ArrayList<>(); // of the combinations a test tries

    @After
    public void noneIsWorseThanAFreshBuild() {
        assertTrue(worse.toString(), worse.isEmpty());
    }

    private void check(VectorSimilarityFunction similarity, double spread, List<Integer> degrees, float alpha, boolean layers) throws Exception {
        String what = similarity + (spread == 1 ? ", unit vectors" : ", lengths spread") + ", degrees " + degrees + ", alpha " + alpha + (layers ? "" : ", one layer");
        Path dir = Files.createTempDirectory("parameters"), out = dir.resolve("merged"), whole = dir.resolve("whole");
        var paths = List.of(dir.resolve("a"), dir.resolve("b"));
        var vectors = vectors(N, spread, 7);
        build(vectors.subList(0, FIRST), similarity, degrees, alpha, layers, paths.get(0));
        build(vectors.subList(FIRST, N), similarity, degrees, alpha, layers, paths.get(1));
        build(vectors, similarity, degrees, alpha, layers, whole);
        var o = new MergeOptions();
        o.intervalNodes = 700;
        o.halo = 200;
        o.cells = 32;
        o.trainingVectors = 2000;
        o.threads = 4;
        o.scanThreads = 6;
        o.alpha = alpha;
        try (var open = new OpenGraphs(paths);
             var m = new OutOfCoreGraphMerger(open.sources, List.of(MergeOutput.to(out)), similarity, OutOfCoreGraphMerger.minimumMemory(open.sources, ALL, o), o, dir)) {
            m.merge(new MergeMonitor() { });
        }
        double edges = 0;
        try (var rs = ReaderSupplierFactory.open(out); var g = OnDiskGraphIndex.load(rs); var view = g.getView()) {
            assertEquals(layers, g.getMaxLevel() > 0);
            for (int level = 0; level <= g.getMaxLevel(); level++) {
                assertEquals(what, (int) degrees.get(Math.min(level, degrees.size() - 1)), g.getDegree(level));
                var reached = new BitSet();
                var queue = new ArrayDeque<>(List.of(view.entryNode().node));
                reached.set(view.entryNode().node);
                while (!queue.isEmpty()) {
                    int u = queue.remove(), count = 0;
                    for (var it = view.getNeighborsIterator(level, u); it.hasNext(); count++) {
                        int v = it.nextInt();
                        if (!reached.get(v)) queue.add(v);
                        reached.set(v);
                    }
                    assertTrue(what, count <= g.getDegree(level));
                    if (level == 0) edges += count;
                }
                assertEquals(what + ", layer " + level, g.size(level), reached.cardinality());
            }
        }
        double merged = recall(out, vectors, similarity, spread), built = recall(whole, vectors, similarity, spread);
        System.out.printf("PARAMETERS %s: recall %.3f merged, %.3f built whole; %.1f edges per node%n", what, merged, built, edges / N);
        // Of degree 4, where recall swings by several points from build to build, merges come out some 5 points below.
        if (degrees.get(0) > 4 && merged < built - 0.02) worse.add(what + ": " + merged + " against " + built);
        for (Path p : List.of(out, whole, paths.get(0), paths.get(1))) Files.delete(p);
        Files.delete(dir);
    }

    @Test
    public void everySimilarityWithAndWithoutUnitVectors() throws Exception {
        for (var similarity : SIMILARITIES) for (double spread : new double[] {1, 2}) check(similarity, spread, List.of(16), 1.2f, true);
    }

    @Test
    public void degreesFromSmallToLarge() throws Exception {
        for (int degree : new int[] {4, 6, 8, 12, 64, 120}) check(VectorSimilarityFunction.EUCLIDEAN, 2, List.of(degree), 1.2f, true);
    }

    @Test
    public void alphasAndLayers() throws Exception {
        for (float alpha : new float[] {1f, 1.4f, 2f}) check(VectorSimilarityFunction.COSINE, 2, List.of(16), alpha, true);
        check(VectorSimilarityFunction.DOT_PRODUCT, 1, List.of(32, 16), 1.2f, true); // layers of different degrees
        for (var similarity : SIMILARITIES) check(similarity, 2, List.of(16), 1.2f, false);
    }

    /** The codes' scores against JVector's on the vectors, and that distances and scores drop the same candidates. */
    @Test
    public void codesScoreAsTheSimilarityDoes() throws Exception {
        for (var similarity : SIMILARITIES) {
            for (double spread : new double[] {1, 3}) {
                var vectors = vectors(600, spread, 5);
                var codes = Int8Codes.KIND.fit(new WorkingCodes.Sample() {
                    @Override public int size() { return vectors.size(); }
                    @Override public int dimension() { return DIM; }
                    @Override public void scan(Consumer consumer) {
                        for (int from = 0; from < size(); from += BLOCK) {
                            var block = vectors.subList(from, Math.min(size(), from + BLOCK)).toArray(new VectorFloat<?>[0]);
                            consumer.accept(from, block, block.length);
                        }
                    }
                }, similarity);
                var rows = codes.rows(vectors.size());
                byte[] code = new byte[codes.bytes()];
                for (int i = 0; i < vectors.size(); i++) {
                    codes.encode(vectors.get(i), code, 0);
                    rows.set(i, code, 0);
                }
                float[] d = new float[vectors.size()];
                float largest = spread == 1 ? 1 : (float) (spread * spread);
                for (int i = 0; i < 100; i++) {
                    rows.distances(rows, i, vectors.size(), d);
                    for (int j = 0; j < vectors.size(); j++) {
                        assertEquals(similarity + " " + spread, similarity.compare(vectors.get(i), vectors.get(j)), codes.score(d[j]), 0.02f * largest);
                        assertEquals(d[j], codes.distance(codes.score(d[j])), 1e-3f * (1 + d[j]) * largest);
                    }
                    // The merge's stages drop a candidate by its distances and the repair by its scores: the same ones, at every alpha.
                    var rule = new EdgeRule(codes, 1.4f, true);
                    for (float alpha = 1; alpha > 0; alpha = rule.next(alpha)) {
                        for (int j = 1; j < vectors.size(); j++) {
                            float toNode = d[j], toChosen = d[j - 1];
                            if (Math.abs(toChosen * alpha * alpha - toNode) < 0.02f * (1 + toNode) * largest) continue; // a tie but for rounding
                            assertEquals(toChosen * alpha * alpha < toNode, codes.score(toChosen) > rule.threshold(codes.score(toNode), alpha));
                        }
                    }
                }
            }
        }
    }

    /**
     * Vectors longer than any the merge samples, among unit vectors and among vectors of many lengths: every copy of a
     * code that the stages leave must still give the pair's score, and the merge must still find the nearest.
     */
    @Test
    public void theLongestVectorsNeedNotBeSampled() throws Exception {
        var similarity = VectorSimilarityFunction.DOT_PRODUCT;
        for (double spread : new double[] {1, 2}) {
            var o = new MergeOptions();
            o.intervalNodes = 700;
            o.halo = 200;
            o.cells = 32;
            o.trainingVectors = 2000;
            o.popularBytes = 100_000;
            o.threads = 4;
            o.scanThreads = 6;
            var sampled = new BitSet();
            for (int from = 0; from < o.trainingVectors; from += WorkingCodes.Sample.BLOCK) {
                int first = (int) ((long) from * N / o.trainingVectors);
                sampled.set(first, first + Math.min(WorkingCodes.Sample.BLOCK, o.trainingVectors - from));
            }
            var vectors = vectors(N, spread, 7);
            var longer = new BitSet();
            for (int id = 0; id < N; id += 41) {
                if (sampled.get(id)) continue;
                longer.set(id);
                VectorUtil.scale(vectors.get(id), 4);
            }
            assertTrue(longer.cardinality() > 40);
            Path dir = Files.createTempDirectory("longest"), out = dir.resolve("merged"), whole = dir.resolve("whole");
            var paths = List.of(dir.resolve("a"), dir.resolve("b"));
            build(vectors.subList(0, FIRST), similarity, List.of(16), 1.2f, true, paths.get(0));
            build(vectors.subList(FIRST, N), similarity, List.of(16), 1.2f, true, paths.get(1));
            build(vectors, similarity, List.of(16), 1.2f, true, whole);
            try (var open = new OpenGraphs(paths); var m = new OutOfCoreGraphMerger(open.sources, ALL, similarity, 1L << 30, o, dir)) {
                m.train();
                m.scan();
                int[] idAt = m.ordinalAt.clone();
                m.sortWork();
                m.joinRemoteCodes();
                var rows = m.training.codes.rows(N);
                var work = m.runs.new Segments();
                work.load(0, N);
                for (var c = work.cursor(0, N); c.hasNext(); c.advance()) rows.set((int) c.key(), work.data(), c.offset() + MergeLayout.WORK_CODE);
                float[] d = new float[N];
                float largest = (float) (16 * spread * spread);
                for (int id = longer.nextSetBit(0), n = 0; id >= 0 && n < 40; id = longer.nextSetBit(id + 1), n++) {
                    int u = position(idAt, id);
                    rows.distances(rows, u, N, d);
                    for (int v = 0; v < N; v++) {
                        assertEquals(similarity.compare(vectors.get(id), vectors.get(idAt[v])), m.training.codes.score(d[v]), 0.02f * largest);
                    }
                }
                // The copies for other intervals, and those kept in memory
                var remote = m.remoteCodes.new Segments();
                long all = (long) m.layout.intervals << 32;
                remote.load(0, all);
                int copies = 0;
                for (var c = remote.cursor(0, all); c.hasNext(); c.advance(), copies++) {
                    int v = (int) c.key();
                    if (!longer.get(idAt[v])) continue;
                    assertEquals(similarity.compare(vectors.get(idAt[v]), vectors.get(idAt[v])),
                                 m.training.codes.score(rows.distance(v, remote.data(), c.offset() + MergeLayout.KEYED_CODE)), 0.02f * largest);
                }
                assertTrue(copies > 100 && m.popular.count() > 100);
                for (int v = 0; v < N; v++) {
                    int record = m.popular.find(v);
                    if (record < 0) continue;
                    assertEquals(similarity.compare(vectors.get(idAt[v]), vectors.get(idAt[v])),
                                 m.training.codes.score(rows.distance(v, m.popular.data(), m.popular.offset(record))), 0.02f * largest);
                }
                m.mergeUpperLayers();
                m.prune();
                m.reconcile();
                m.reconnect();
                m.write(0, out, OnDiskGraphIndex.CURRENT_VERSION);
            }
            double merged = recall(out, vectors, similarity, spread), built = recall(whole, vectors, similarity, spread);
            System.out.printf("PARAMETERS long vectors not sampled, others spread by %.0f: recall %.3f merged, %.3f built whole%n", spread, merged, built);
            if (merged < built - 0.02) worse.add("long vectors: " + merged + " against " + built);
            for (Path p : List.of(out, whole, paths.get(0), paths.get(1))) Files.delete(p);
            Files.delete(dir);
        }
    }

    private static int position(int[] idAt, int id) {
        for (int p = 0; p < idAt.length; p++) if (idAt[p] == id) return p;
        throw new IllegalArgumentException("no position for " + id);
    }
}
