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
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import org.junit.AfterClass;
import org.junit.BeforeClass;
import org.junit.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeSet;

import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.ALL;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.DIM;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.FIRST;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.N;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.paths;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.sources;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.vectors;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

/** Runs the merge stage by stage and compares what each leaves behind with a brute-force answer. */
public class TestMergeStages {
    private static Path work;
    // By position: the source edges as positions, and the vectors
    private OutOfCoreGraphMerger m;
    private int[] idAt, positionOf;
    private List<List<Integer>> sourceEdges;
    private Int8Rows rows;

    @BeforeClass
    public static void setUp() throws Exception {
        TestSourceScan.buildSources();
        work = Files.createTempDirectory("merge-stages");
    }

    @AfterClass
    public static void tearDown() throws Exception {
        Files.delete(work); // fails unless every stage cleaned up
        TestSourceScan.deleteSources();
    }

    private static MergeOptions options() {
        var o = new MergeOptions();
        o.trainingVectors = 2000;
        o.cells = 32;
        o.intervalNodes = 700; // nine intervals, the last one short
        o.halo = 64;
        o.tileNodes = 50;
        o.poolSize = 64;
        o.sortBytes = 300_000; // several runs
        o.popularBytes = 600L * (DIM + 20); // a tenth of the nodes
        o.threads = 4;
        o.scanThreads = 6;
        o.reconnect = false; // TestReconnect has it
        return o;
    }

    /** A merger that has scanned the sources, and the scan's result by brute force. */
    private OutOfCoreGraphMerger scanned() throws Exception {
        return scanned(options());
    }

    private OutOfCoreGraphMerger scanned(MergeOptions options) throws Exception {
        m = new OutOfCoreGraphMerger(sources, ALL, VectorSimilarityFunction.DOT_PRODUCT, 1L << 30, options, work);
        m.train();
        m.scan();
        idAt = m.ordinalAt.clone();
        positionOf = m.positionOf.clone();
        List<Integer>[] edges = new List[N];
        for (int s = 0; s < 2; s++) {
            int base = s == 0 ? 0 : FIRST;
            try (var rs = ReaderSupplierFactory.open(paths.get(s)); var g = OnDiskGraphIndex.load(rs); var view = g.getView()) {
                for (int i = 0; i < g.size(0); i++) {
                    var list = new ArrayList<Integer>();
                    for (var it = view.getNeighborsIterator(0, i); it.hasNext(); ) list.add(positionOf[base + it.nextInt()]);
                    edges[positionOf[base + i]] = list;
                }
            }
        }
        sourceEdges = Arrays.asList(edges);
        rows = new Int8Rows(N, DIM);
        for (int p = 0; p < N; p++) rows.set(p, code(p), 0);
        return m;
    }

    private byte[] code(int position) {
        return TestSourceScan.code(m.training, idAt[position]);
    }

    private boolean second(int position) {
        return idAt[position] >= FIRST;
    }

    private float d2(int a, int b) {
        return VectorUtil.squareL2Distance(vectors.get(idAt[a]), vectors.get(idAt[b]));
    }

    /** The interval's neighbours outside it and its halo. */
    private Set<Integer> remote(int p) {
        var remote = new TreeSet<Integer>();
        for (int u = m.layout.start(p); u < m.layout.end(p); u++) {
            for (int v : sourceEdges.get(u)) if (v < m.layout.haloStart(p) || v >= m.layout.haloEnd(p)) remote.add(v);
        }
        return remote;
    }

    @Test
    public void int8DistancesFollowTheVectors() throws Exception {
        try (var merger = scanned()) {
            float[] out = new float[100];
            for (int a = 0; a < 100; a++) {
                rows.distances(rows, a, 100, out);
                assertEquals(0, out[a], 1e-5);
                for (int b = 0; b < 100; b++) assertEquals(d2(a, b), out[b], 0.03);
            }
        }
    }

    @Test
    public void workRecordsAreSortedByPosition() throws Exception {
        try (var merger = scanned()) {
            m.sortWork();
            assertTrue(m.runs.runCount() > 3);
            var segments = m.runs.new Segments();
            segments.load(0, N);
            int p = 0;
            int[] edges = new int[m.layout.degree];
            for (var c = segments.cursor(0, N); c.hasNext(); c.advance(), p++) {
                byte[] d = segments.data();
                int at = c.offset(), meta = MergeLayout.getInt(d, at + MergeLayout.WORK_META);
                assertEquals(p, c.key());
                assertEquals(idAt[p], MergeLayout.getInt(d, at + MergeLayout.WORK_ID));
                assertEquals(second(p) ? 1 : 0, Interval.origin(meta));
                assertArrayEquals(code(p), Arrays.copyOfRange(d, at + MergeLayout.WORK_CODE, at + MergeLayout.WORK_CODE + DIM + 16));
                MergeLayout.getInts(d, at + m.layout.workAdjacency, edges, 0, Interval.degree(meta));
                assertEquals(sourceEdges.get(p), boxed(edges, Interval.degree(meta)));
            }
            assertEquals(N, p);
        }
    }

    private static List<Integer> boxed(int[] a, int n) {
        var list = new ArrayList<Integer>();
        for (int i = 0; i < n; i++) list.add(a[i]);
        return list;
    }

    @Test
    public void everyIntervalGetsExactlyItsOutsideNeighbours() throws Exception {
        try (var merger = scanned()) {
            m.sortWork();
            m.joinRemoteCodes();
            assertTrue(m.popular.count() > 100 && m.popular.count() <= 600);
            var segments = m.remoteCodes.new Segments();
            for (int p = 0; p < m.layout.intervals; p++) {
                segments.load((long) p << 32, (long) (p + 1) << 32);
                var found = new ArrayList<Integer>();
                for (var c = segments.cursor((long) p << 32, (long) (p + 1) << 32); c.hasNext(); c.advance()) {
                    int v = (int) c.key(), at = c.offset() + MergeLayout.KEYED_CODE;
                    found.add(v);
                    assertArrayEquals(code(v), Arrays.copyOfRange(segments.data(), at, at + DIM + 16));
                }
                // What an interval wants was sent to it, or is popular, and not both.
                var expected = remote(p);
                expected.removeIf(v -> m.popular.find(v) >= 0);
                assertEquals(new ArrayList<>(expected), found);
            }
        }
    }

    @Test
    public void intervalsLoadWithHaloAndNeighbours() throws Exception {
        try (var merger = scanned(); var loaders = new Workers("load", 3)) {
            m.sortWork();
            m.joinRemoteCodes();
            var work = m.runs.new Segments();
            Interval previous = null, interval = new Interval(m.layout, work, m.remoteCodes, null, m.popular), spare = new Interval(m.layout, work, m.remoteCodes, null, m.popular);
            var one = new Int8Rows(1, DIM);
            float[] distance = new float[1];
            for (int p = 0; p < m.layout.intervals; p++) {
                interval.load(p, previous, loaders);
                assertEquals(Math.max(0, p * 700 - 64), interval.lo);
                assertEquals(Math.min(N, (p + 1) * 700 + 64), interval.hi);
                for (int v = interval.lo; v < interval.hi; v++) {
                    int slot = v - interval.lo, degree = Interval.degree(interval.meta[slot]);
                    assertEquals(second(v) ? 1 : 0, Interval.origin(interval.meta[slot]));
                    assertEquals(sourceEdges.get(v), boxed(Arrays.copyOfRange(interval.adjacency, slot * m.layout.degree, (slot + 1) * m.layout.degree), degree));
                    assertEquals(nearestCells(v).subList(1, 4), boxed(Arrays.copyOfRange(interval.near, slot * 3, slot * 3 + 3), 3));
                    assertArrayEquals(code(v), Arrays.copyOfRange(interval.codes, slot * (DIM + 16), (slot + 1) * (DIM + 16)));
                }
                var remote = remote(p);
                assertEquals(remote.stream().filter(v -> m.popular.find(v) < 0).count(), interval.remoteCount());
                for (int v = 0; v < N; v++) {
                    boolean present = v >= interval.lo && v < interval.hi || remote.contains(v) || m.popular.find(v) >= 0;
                    assertEquals(present, interval.vector(v, one, 0));
                    if (!present) continue;
                    one.distances(rows, v, 1, distance);
                    assertEquals(0, distance[0], 1e-5);
                }
                Interval t = previous == null ? spare : previous;
                previous = interval;
                interval = t;
            }
        }
    }

    /** The provisional edges of every node, by position, in the order chosen. */
    private Map<Integer, List<Integer>> provisional() throws Exception {
        var all = new HashMap<Integer, List<Integer>>();
        var image = new ProvisionalInterval(m.layout);
        try (var disk = new Disk(2)) {
            for (int p = 0; p < m.layout.intervals; p++) {
                image.read(m.provisional(p), disk);
                for (int u = m.layout.start(p); u < m.layout.end(p); u++) {
                    int i = u - m.layout.start(p);
                    var edges = new ArrayList<Integer>();
                    for (int e = 0; e < image.count(i); e++) edges.add(image.edge(i, e));
                    all.put(u, edges);
                }
            }
        }
        return all;
    }

    /** The cells of the four centroids nearest to {@code u}. */
    private List<Integer> nearestCells(int u) {
        int k = m.training.clusters.count;
        var centroids = new Int8Rows(k, DIM);
        var order = new ArrayList<Integer>();
        for (int c = 0; c < k; c++) {
            m.training.clusters.centroid(c, centroids, c);
            order.add(c);
        }
        float[] d = new float[k];
        centroids.distances(rows, u, k, d);
        order.sort((a, b) -> Float.compare(d[a], d[b]));
        return order.subList(0, 4);
    }

    /** The diversity rule over {@code pool}, written out on pairs of vectors. */
    private List<Integer> choose(int u, List<Integer> pool) {
        return choose(u, pool, m.layout.degree);
    }

    private List<Integer> choose(int u, List<Integer> pool, int degree) {
        var order = new ArrayList<>(pool);
        order.sort((a, b) -> Float.compare(distance(u, a), distance(u, b)));
        var edges = new ArrayList<Integer>();
        for (float alpha : new float[] {1f, 1.2f}) {
            for (int c : order) {
                if (edges.size() == degree || edges.contains(c)) continue;
                float limit = distance(u, c) / (alpha * alpha);
                if (edges.stream().allMatch(j -> !(distance(c, j) < limit))) edges.add(c);
            }
        }
        return edges;
    }

    private float distance(int a, int b) {
        var one = new Int8Rows(1, DIM);
        one.set(0, rows, b);
        float[] out = new float[1];
        one.distances(rows, a, 1, out);
        return out[0];
    }

    @Test
    public void pruningChoosesFromTheRightCandidatesAndStagesNewEdges() throws Exception {
        try (var merger = scanned()) {
            m.sortWork();
            m.joinRemoteCodes();
            m.prune();
            var provisional = provisional();
            var cells = m.cells;
            var expectedNew = new TreeSet<Long>();
            for (int u = 0; u < N; u++) {
                int p = m.layout.intervalOf(u), lo = m.layout.haloStart(p), hi = m.layout.haloEnd(p), node = u;
                var inMemory = remote(p);
                var window = new ArrayList<Integer>();
                var nearCells = nearestCells(u);
                for (int v = lo; v < hi; v++) if (second(v) != second(u) && nearCells.contains(cells.cellOf(v))) window.add(v);
                List<Integer> expected = sourceEdges.get(u);
                if (!window.isEmpty()) {
                    window.sort((a, b) -> Float.compare(distance(node, a), distance(node, b)));
                    var others = new ArrayList<>(window);
                    for (int seed : window.subList(0, Math.min(8, window.size()))) {
                        for (int v : sourceEdges.get(seed)) {
                            if (!others.contains(v) && (v >= lo && v < hi || inMemory.contains(v) || m.popular.find(v) >= 0)) others.add(v);
                        }
                    }
                    others.sort((a, b) -> Float.compare(distance(node, a), distance(node, b)));
                    var pool = new ArrayList<>(sourceEdges.get(u));
                    pool.addAll(others.subList(0, Math.min(others.size(), 64 - pool.size())));
                    expected = choose(u, pool);
                }
                assertEquals("node " + u, expected, provisional.get(u));
                for (int v : expected) {
                    if (second(v) != second(u)) expectedNew.add((long) v << 32 | u);
                }
            }
            assertTrue(expectedNew.size() > N);
            var staged = new TreeSet<Long>();
            var segments = m.links.new Segments();
            segments.load(0, (long) N << 32);
            for (var c = segments.cursor(0, (long) N << 32); c.hasNext(); c.advance()) assertTrue(staged.add(c.key()));
            // Every interval a new edge points into has the source's vector, or was sent it, once.
            var sent = new TreeSet<Long>();
            segments = m.visitors.new Segments();
            segments.load(0, (long) m.layout.intervals << 32);
            for (var c = segments.cursor(0, (long) m.layout.intervals << 32); c.hasNext(); c.advance()) {
                assertTrue(sent.add(c.key()));
                int at = c.offset() + MergeLayout.KEYED_CODE;
                assertArrayEquals(code((int) c.key()), Arrays.copyOfRange(segments.data(), at, at + DIM + 16));
            }
            var expectedSent = new TreeSet<Long>();
            for (long edge : expectedNew) {
                int p = m.layout.intervalOf((int) (edge >>> 32)), source = (int) edge;
                boolean there = source >= m.layout.haloStart(p) && source < m.layout.haloEnd(p) || m.popular.find(source) >= 0;
                if (!there) expectedSent.add((long) p << 32 | source);
            }
            assertTrue(expectedSent.size() > 100);
            assertEquals(expectedSent, sent);
            assertEquals(expectedNew, staged);
        }
    }

    @Test
    public void reverseEdgesAreOfferedAndEdgesChosenAgain() throws Exception {
        try (var merger = scanned()) {
            m.sortWork();
            m.joinRemoteCodes();
            m.prune();
            var before = provisional();
            var offers = new HashMap<Integer, List<Integer>>();
            for (int u = 0; u < N; u++) {
                for (int v : before.get(u)) {
                    if (second(u) != second(v) && !before.get(v).contains(u)) offers.computeIfAbsent(v, k -> new ArrayList<>()).add(u);
                }
            }
            m.reconcile();
            var after = finalEdges();
            assertEquals(N, after.size());
            int changed = 0;
            for (int u = 0; u < N; u++) {
                int node = u;
                List<Integer> expected = before.get(u), offered = offers.get(u);
                if (offered != null) {
                    offered.sort((a, b) -> Float.compare(distance(node, a), distance(node, b)));
                    var pool = new ArrayList<>(expected);
                    pool.addAll(offered.subList(0, Math.min(offered.size(), 64 - pool.size())));
                    expected = choose(u, pool);
                    changed++;
                }
                var now = new ArrayList<Integer>();
                for (int id : after.get(idAt[u])) now.add(positionOf[id]);
                assertEquals("node " + u, expected, now);
            }
            assertTrue(changed > 100);
        }
    }

    @Test
    public void upperLayersMergeLikeTheBaseLayer() throws Exception {
        for (int whole : new int[] {100_000, 0}) { // comparing all nodes, then by cells
            var options = options();
            options.wholeLayerNodes = whole;
            try (var merger = scanned(options)) {
                m.mergeUpperLayers();
                assertTrue(m.upper[0].length > 0);
                for (int level = 1; level <= m.upper[0].length; level++) {
                    var layer = m.upper[0][level - 1];
                    var source = new HashMap<Integer, List<Integer>>(); // by position in the base layer, as the edges
                    for (int s = 0; s < 2; s++) {
                        int base = s == 0 ? 0 : FIRST;
                        try (var rs = ReaderSupplierFactory.open(paths.get(s)); var g = OnDiskGraphIndex.load(rs); var view = g.getView()) {
                            if (level > g.getMaxLevel()) continue;
                            for (var nodes = g.getNodes(level); nodes.hasNext(); ) {
                                int node = nodes.nextInt();
                                var list = new ArrayList<Integer>();
                                for (var it = view.getNeighborsIterator(level, node); it.hasNext(); ) list.add(positionOf[base + it.nextInt()]);
                                source.put(positionOf[base + node], list);
                            }
                        }
                    }
                    assertEquals(source.size(), layer.ids.length);
                    var before = new HashMap<Integer, List<Integer>>();
                    for (int u : source.keySet()) {
                        var others = new ArrayList<Integer>();
                        var cells = nearestCells(u);
                        for (int v : source.keySet()) if (second(v) != second(u) && (whole > 0 || cells.contains(m.cells.cellOf(v)))) others.add(v);
                        others.sort((a, b) -> Float.compare(distance(u, a), distance(u, b)));
                        if (others.isEmpty()) {
                            before.put(u, source.get(u));
                            continue;
                        }
                        for (int seed : new ArrayList<>(others.subList(0, Math.min(8, others.size())))) {
                            for (int v : source.get(seed)) if (!others.contains(v)) others.add(v);
                        }
                        others.sort((a, b) -> Float.compare(distance(u, a), distance(u, b)));
                        var pool = new ArrayList<>(source.get(u));
                        pool.addAll(others.subList(0, Math.min(others.size(), 64 - pool.size())));
                        before.put(u, choose(u, pool, layer.degree));
                    }
                    for (int i = 0; i < layer.ids.length; i++) {
                        int u = positionOf[layer.ids[i]];
                        var offered = new ArrayList<Integer>();
                        for (int v : before.keySet()) if (second(v) != second(u) && before.get(v).contains(u) && !before.get(u).contains(v)) offered.add(v);
                        List<Integer> expected = before.get(u);
                        if (!offered.isEmpty()) {
                            offered.sort((a, b) -> Float.compare(distance(u, a), distance(u, b)));
                            var pool = new ArrayList<>(expected);
                            pool.addAll(offered.subList(0, Math.min(offered.size(), 64 - pool.size())));
                            expected = choose(u, pool, layer.degree);
                        }
                        var now = new ArrayList<Integer>();
                        for (int e = 0; e < layer.counts[i]; e++) now.add(positionOf[layer.edges[i * layer.degree + e]]);
                        assertEquals("layer " + level + " node " + layer.ids[i], expected, now);
                    }
                }
            }
        }
    }

    private Map<Integer, List<Integer>> finalEdges() throws Exception {
        var segments = m.adjacency.new Segments();
        segments.load(0, N);
        var edges = new HashMap<Integer, List<Integer>>();
        int[] buf = new int[m.layout.degree];
        for (var c = segments.cursor(0, N); c.hasNext(); c.advance()) {
            int n = MergeLayout.getInt(segments.data(), c.offset() + MergeLayout.FINAL_DEGREE);
            MergeLayout.getInts(segments.data(), c.offset() + MergeLayout.FINAL_ADJACENCY, buf, 0, n);
            assertTrue(edges.put((int) c.key(), boxed(buf, n)) == null);
        }
        return edges;
    }

    @Test
    public void theIndexHoldsTheFinalEdgesAndIsSearchable() throws Exception {
        Path out = Files.createTempDirectory("merged").resolve("index");
        try (var merger = scanned()) {
            int entry = m.entries[0];
            m.mergeUpperLayers();
            var upper = m.upper[0];
            m.sortWork();
            m.joinRemoteCodes();
            m.prune();
            m.reconcile();
            var edges = finalEdges();
            m.reconnect();
            m.write(0, out, OnDiskGraphIndex.CURRENT_VERSION);
            try (var rs = ReaderSupplierFactory.open(out); var g = OnDiskGraphIndex.load(rs); var view = g.getView()) {
                assertEquals(N, g.size(0));
                assertEquals(upper.length, g.getMaxLevel());
                for (int level = 1; level <= upper.length; level++) {
                    var layer = upper[level - 1];
                    assertEquals(layer.ids.length, g.size(level));
                    for (int i = 0; i < layer.ids.length; i++) {
                        var found = new ArrayList<Integer>();
                        for (var it = view.getNeighborsIterator(level, layer.ids[i]); it.hasNext(); ) found.add(it.nextInt());
                        assertEquals(boxed(Arrays.copyOfRange(layer.edges, i * layer.degree, (i + 1) * layer.degree), layer.counts[i]), found);
                    }
                }
                assertEquals(upper.length, view.entryNode().level);
                assertEquals(entry, view.entryNode().node);
                for (int id = 0; id < N; id++) {
                    assertEquals(vectors.get(id), view.getVector(id));
                    var found = new ArrayList<Integer>();
                    for (var it = view.getNeighborsIterator(0, id); it.hasNext(); ) found.add(it.nextInt());
                    assertEquals(edges.get(id), found);
                }
                int hits = 0;
                var r = new Random(9);
                for (int q = 0; q < 100; q++) {
                    var query = vectors.get(r.nextInt(N));
                    float[] scores = new float[N];
                    for (int id = 0; id < N; id++) scores[id] = VectorUtil.dotProduct(query, vectors.get(id));
                    float[] sorted = scores.clone();
                    Arrays.sort(sorted);
                    for (var node : GraphSearcher.search(query, 10, 100, view, VectorSimilarityFunction.DOT_PRODUCT, g, Bits.ALL).getNodes()) {
                        if (scores[node.node] >= sorted[N - 10]) hits++;
                    }
                }
                assertTrue("recall " + hits / 1000.0, hits > 950);
            }
        }
        Files.delete(out);
        Files.delete(out.getParent());
    }
}
