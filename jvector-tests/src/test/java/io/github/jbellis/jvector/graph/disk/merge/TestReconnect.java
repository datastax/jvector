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
import org.junit.AfterClass;
import org.junit.BeforeClass;
import org.junit.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.BitSet;
import java.util.HashSet;
import java.util.concurrent.ForkJoinPool;
import java.util.function.IntPredicate;
import java.util.stream.IntStream;

import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.ALL;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.N;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.sources;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.vectors;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/** The orphan repair's guarantees, checked on the finished index by a walk of their own, not by the repair's. */
public class TestReconnect {
    private static Path work;

    @BeforeClass
    public static void setUp() throws Exception {
        TestSourceScan.buildSources();
        work = Files.createTempDirectory("reconnect");
    }

    @AfterClass
    public static void tearDown() throws Exception {
        Files.delete(work);
        TestSourceScan.deleteSources();
    }

    private static MergeOptions options(boolean reconnect) {
        var o = new MergeOptions();
        o.trainingVectors = 2000;
        o.cells = 32;
        o.intervalNodes = 700; // nine intervals, the last one short
        o.halo = 64;
        o.poolSize = 64;
        o.threads = 4;
        o.scanThreads = 6;
        o.reconnect = reconnect;
        return o;
    }

    private static final class Result {
        int unreached; // in the base layer
        double degree;
        double found;  // share of the nodes cut off that a search for their own vector returns
    }

    /** Merges without edges to the positions {@code cutOff} names, and checks what every merged index must keep to. */
    private Result merge(boolean reconnect, IntPredicate cutOff) throws Exception {
        Path out = work.resolve("merged");
        var cut = new BitSet();
        try (var m = new OutOfCoreGraphMerger(sources, ALL, VectorSimilarityFunction.DOT_PRODUCT, 1L << 30, options(reconnect), work)) {
            m.train();
            m.scan();
            int entry = m.positionOf[m.entries[0]];
            m.cutOff = position -> position != entry && cutOff.test(position);
            for (int p = 0; p < N; p++) if (m.cutOff.test(p)) cut.set(m.ordinalAt[p]);
            m.mergeUpperLayers();
            m.sortWork();
            m.joinRemoteCodes();
            m.prune();
            m.reconcile();
            m.reconnect();
            m.write(0, out, OnDiskGraphIndex.CURRENT_VERSION);
        }
        var result = new Result();
        try (var rs = ReaderSupplierFactory.open(out); var g = OnDiskGraphIndex.load(rs); var view = g.getView()) {
            for (int level = 0; level <= g.getMaxLevel(); level++) {
                var reached = new BitSet();
                long inDegree = 0;
                var queue = new ArrayDeque<Integer>();
                reached.set(view.entryNode().node);
                queue.add(view.entryNode().node);
                while (!queue.isEmpty()) {
                    int u = queue.remove();
                    var targets = new HashSet<Integer>();
                    for (var it = view.getNeighborsIterator(level, u); it.hasNext(); ) {
                        int v = it.nextInt();
                        assertTrue("a node links to itself or twice to another", v != u && targets.add(v));
                        if (!reached.get(v)) {
                            reached.set(v);
                            queue.add(v);
                        }
                    }
                    assertTrue(targets.size() <= g.getDegree(level));
                    inDegree += targets.size();
                }
                int unreached = g.size(level) - reached.cardinality();
                if (level == 0) result.degree = (double) inDegree / N;
                if (level == 0) result.unreached = unreached;
                else if (reconnect) assertEquals("layer " + level, 0, unreached);
            }
            int found = 0;
            for (int id : cut.stream().toArray()) {
                var nodes = GraphSearcher.search(vectors.get(id), 10, 100, view, VectorSimilarityFunction.DOT_PRODUCT, g, Bits.ALL).getNodes();
                if (IntStream.range(0, nodes.length).anyMatch(i -> nodes[i].node == id)) found++;
            }
            result.found = cut.isEmpty() ? 1 : (double) found / cut.cardinality();
        }
        Files.delete(out);
        return result;
    }

    private void check(String what, int least, double findable, IntPredicate cutOff) throws Exception {
        int before = merge(false, cutOff).unreached;
        assertTrue(what + ": only " + before + " unreached without the repair", before >= least);
        var after = merge(true, cutOff);
        System.out.printf("RECONNECT %s: %d of %d unreached before, %d after; %.1f%% of those cut off find themselves; %.1f edges per node%n", what, before, N, after.unreached, 100 * after.found, after.degree);
        assertEquals(what, 0, after.unreached);
        assertTrue(what + ": " + after.found, after.found >= findable);
    }

    @Test
    public void everyNodeOfAnOrdinaryMergeIsReached() throws Exception {
        check("nothing cut off", 0, 1, p -> false);
    }

    @Test
    public void thousandsCutOffAreReached() throws Exception {
        check("two in five", 2300, 0.9, p -> p % 5 < 2);
    }

    /** Nothing in the interval's memory is reached, so its nodes have to be linked from another. */
    @Test
    public void aWholeIntervalCutOffIsReached() throws Exception {
        check("an interval", 700, 0.9, p -> p >= 1400 && p < 2100);
    }

    /** Only the entry node is reached: every node hangs from it or from one repaired before, and lists fill with tree edges. */
    @Test
    public void everythingCutOffIsReached() throws Exception {
        check("all but the entry", N - 1, 0, p -> true);
    }

    @Test
    public void layersInMemoryAreReached() throws Exception {
        try (var m = new OutOfCoreGraphMerger(sources, ALL, VectorSimilarityFunction.DOT_PRODUCT, 1L << 30, options(false), work)) {
            m.train();
            m.scan();
            m.mergeUpperLayers();
            var layers = m.upper[0];
            int[] ids = layers[0].ids, same = IntStream.range(0, ids.length).toArray();
            byte[] codes = new byte[ids.length * m.layout.codeBytes];
            for (int i = 0; i < ids.length; i++) m.training.codes.encode(vectors.get(ids[i]), codes, i * m.layout.codeBytes);
            for (var layer : layers) { // drop the edges to two nodes in five
                for (int i = 0; i < layer.ids.length; i++) {
                    int kept = 0;
                    for (int e = i * layer.degree; e < i * layer.degree + layer.counts[i]; e++) {
                        if (layer.edges[e] == m.entries[0] || layer.edges[e] % 5 >= 2) layer.edges[i * layer.degree + kept++] = layer.edges[e];
                    }
                    layer.counts[i] = kept;
                }
            }
            assertTrue(unreached(layers[0], m.entries[0]) > 10);
            var pool = new ForkJoinPool(4);
            new UpperRepair(layers, ids, same, same, codes, 0, m.layout.codeBytes, m.entries[0]).run(new EdgeRule(m.training.codes, 1.2f, true), pool);
            pool.shutdown();
            for (var layer : layers) assertEquals(0, unreached(layer, m.entries[0]));
        }
    }

    private static int unreached(UpperLayers.Layer layer, int entry) {
        var reached = new BitSet();
        var queue = new ArrayDeque<Integer>();
        reached.set(entry);
        queue.add(entry);
        while (!queue.isEmpty()) {
            int i = java.util.Arrays.binarySearch(layer.ids, queue.remove());
            for (int e = i * layer.degree; e < i * layer.degree + layer.counts[i]; e++) {
                if (reached.get(layer.edges[e])) continue;
                reached.set(layer.edges[e]);
                queue.add(layer.edges[e]);
            }
        }
        return layer.ids.length - reached.cardinality();
    }
}
