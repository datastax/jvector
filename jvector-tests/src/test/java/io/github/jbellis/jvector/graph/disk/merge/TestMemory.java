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
import io.github.jbellis.jvector.graph.BatchedVectorValues;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.VectorAccess;
import io.github.jbellis.jvector.graph.VectorCursor;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.AfterClass;
import org.junit.BeforeClass;
import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;
import java.util.Random;
import java.util.stream.IntStream;

import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.ALL;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.N;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.sources;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.vectors;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/** That a merge keeps to its memory limit, and that the limit changes how it works but not what it makes. */
public class TestMemory {
    private static final VectorSimilarityFunction SIMILARITY = VectorSimilarityFunction.DOT_PRODUCT;
    private static Path work;

    @BeforeClass
    public static void setUp() throws Exception {
        TestSourceScan.buildSources();
        work = Files.createTempDirectory("memory");
    }

    @AfterClass
    public static void tearDown() throws Exception {
        Files.delete(work);
        TestSourceScan.deleteSources();
    }

    private static MergeOptions options() {
        var o = new MergeOptions();
        o.trainingVectors = 2000;
        o.cells = 32;
        o.intervalNodes = 700;
        o.halo = 64;
        o.poolSize = 64;
        o.sortBytes = 300_000;
        o.popularBytes = 600L * (TestSourceScan.DIM + 20);
        o.threads = 4;
        o.scanThreads = 6;
        o.reconnect = false; // which nodes take edges may differ from run to run
        return o;
    }

    @Test
    public void budgetRefusesWhatDoesNotFit() {
        var budget = new MemoryBudget(100);
        var a = budget.reserve("a", 60);
        assertEquals(40, budget.available());
        assertThrows(IllegalStateException.class, () -> budget.reserve("b", 41));
        assertEquals(60, budget.held());
        var c = budget.reserve("c", 40);
        a.close();
        a.close();
        assertEquals(40, budget.held());
        assertEquals(100, budget.takePeak());
        assertEquals(40, budget.takePeak());
        c.close();
        assertEquals(0, budget.held());
    }

    /** Over graphs from a thousand to a billion nodes: within the limit, growing with it, and refused below the minimum. */
    @Test
    public void plansFitTheirLimits() {
        var o = new MergeOptions();
        o.threads = 16;
        o.scanThreads = 24;
        long before = 0;
        for (int n : new int[] {1000, 100_000, 2_000_000, 20_000_000, 1_000_000_000}) {
            int[] layers = {n / 32, n / 1024};
            var g = new MemoryPlan.Graphs(2, 1, n, n, n, n, 4, 32, 384, 3400, 1672, 0, layers, new int[] {32, 32}, layers[0] * 200L);
            var least = MemoryPlan.minimum(g, o);
            assertTrue(least.bytes > before);
            before = least.bytes;
            assertThrows(IllegalArgumentException.class, () -> MemoryPlan.within(least.bytes - 1, g, o));
            MemoryPlan last = least;
            for (double times : new double[] {1, 1.1, 1.5, 2, 4, 16}) {
                long limit = (long) (least.bytes * times);
                var plan = MemoryPlan.within(limit, g, o);
                assertTrue(plan + " for " + limit, plan.bytes <= limit);
                assertTrue(plan.intervalNodes >= least.intervalNodes && plan.sortBytes >= least.sortBytes && plan.popularBytes >= least.popularBytes);
                assertTrue(plan.bytes >= last.bytes);
                last = plan;
            }
            assertTrue(last.readAhead && last.upperBeside);
        }
    }

    private List<List<Integer>> merge(long limit, List<MergeSource> inputs, int intervals) throws Exception {
        Path out = work.resolve("merged");
        var options = options();
        options.intervalsInMemory = intervals;
        try (var m = new OutOfCoreGraphMerger(inputs, ALL, SIMILARITY, limit, options, work)) {
            long base = m.budget.held();
            m.train();
            assertEquals(base, m.budget.held());
            m.scan();
            m.mergeUpperLayers();
            m.sortWork();
            m.joinRemoteCodes();
            m.prune();
            m.reconcile();
            m.reconnect();
            m.write(0, out, OnDiskGraphIndex.CURRENT_VERSION);
            m.adjacency.close();
            long layers = 0;
            for (var layer : m.upper[0]) layers += 4L * (layer.counts.length + layer.edges.length + layer.ids.length);
            assertEquals("everything else was given back", base + layers, m.budget.held());
        }
        var edges = new ArrayList<List<Integer>>();
        try (var rs = ReaderSupplierFactory.open(out); var g = OnDiskGraphIndex.load(rs); var view = g.getView()) {
            assertEquals(N, g.size(0));
            for (int level = 0; level <= g.getMaxLevel(); level++) {
                for (var nodes = level == 0 ? IntStream.range(0, N).iterator() : g.getNodes(level); nodes.hasNext(); ) {
                    var list = new ArrayList<>(List.of(level));
                    for (var it = view.getNeighborsIterator(level, nodes.next()); it.hasNext(); ) list.add(it.nextInt());
                    edges.add(list);
                }
            }
            for (int id = 0; id < N; id += 97) assertEquals(vectors.get(id), view.getVector(id));
        }
        Files.delete(out);
        return edges;
    }

    @Test
    public void theLimitDoesNotChangeTheGraph() throws Exception {
        long least = OutOfCoreGraphMerger.minimumMemory(sources, ALL, options());
        assertThrows(IllegalArgumentException.class, () -> new OutOfCoreGraphMerger(sources, ALL, SIMILARITY, least - 1, options(), work));
        var roomy = merge(1L << 30, sources, 2);
        assertEquals(roomy, merge(least, sources, 2));
        assertEquals("one interval at a time", roomy, merge(1L << 30, sources, 1));
    }

    /** The repair is within the limit as well, and gives back all but the lists it changed. */
    @Test
    public void theRepairKeepsToTheLimit() throws Exception {
        var options = options();
        options.reconnect = true;
        long least = OutOfCoreGraphMerger.minimumMemory(sources, ALL, options);
        try (var m = new OutOfCoreGraphMerger(sources, ALL, SIMILARITY, least, options, work)) {
            m.cutOff = position -> position % 7 == 3;
            m.train();
            m.scan();
            m.mergeUpperLayers();
            m.sortWork();
            m.joinRemoteCodes();
            m.prune();
            m.reconcile();
            m.reconnect();
            Path out = work.resolve("merged");
            m.write(0, out, OnDiskGraphIndex.CURRENT_VERSION);
            try (var rs = ReaderSupplierFactory.open(out); var g = OnDiskGraphIndex.load(rs); var view = g.getView()) {
                var reached = new BitSet();
                var queue = new ArrayDeque<>(List.of(view.entryNode().node));
                reached.set(view.entryNode().node);
                while (!queue.isEmpty()) {
                    for (var it = view.getNeighborsIterator(0, queue.remove()); it.hasNext(); ) {
                        int v = it.nextInt();
                        if (!reached.get(v)) queue.add(v);
                        reached.set(v);
                    }
                }
                assertEquals("the repair was done", N, reached.cardinality());
            }
            Files.delete(out);
        }
    }

    /** The stages reserve before they allocate, so one that cannot have what it needs says so, and leaves no files. */
    @Test
    public void anIntervalThatDoesNotFitFailsClearly() throws Exception {
        try (var m = new OutOfCoreGraphMerger(sources, ALL, SIMILARITY, 1L << 30, options(), work)) {
            m.train();
            m.scan();
            m.sortWork();
            m.joinRemoteCodes();
            m.budget.reserve("filler", m.budget.available() - (1L << 19));
            var e = assertThrows(IllegalStateException.class, m::prune);
            assertTrue(e.getMessage(), e.getMessage().contains("memory limit"));
        }
    }

    /** Graphs that store NVQ vectors merge with the full-precision ones from elsewhere, and not without them. */
    @Test
    public void vectorsMayComeFromOutsideTheGraphs() throws Exception {
        var expected = merge(1L << 30, sources, 2);
        assertEquals(expected, merge(1L << 30, withVectors(sources), 2));

        var nvqPaths = List.of(work.resolve("nvq0"), work.resolve("nvq1"));
        var nvqSources = new ArrayList<MergeSource>();
        var opened = new ArrayList<AutoCloseable>();
        var mean = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(TestSourceScan.DIM);
        try {
            for (int s = 0; s < 2; s++) {
                int base = s == 0 ? 0 : TestSourceScan.FIRST;
                var nvq = NVQuantization.create(mean, 2);
                try (var writer = new OnDiskGraphIndexWriter.Builder(sources.get(s).graph, nvqPaths.get(s)).with(new NVQ(nvq)).build()) {
                    writer.write(Feature.singleStateFactory(FeatureId.NVQ_VECTORS, i -> new NVQ.State(nvq.encode(vectors.get(base + i)))));
                }
                var rs = ReaderSupplierFactory.open(nvqPaths.get(s));
                var g = OnDiskGraphIndex.load(rs);
                opened.add(g);
                opened.add(rs);
                nvqSources.add(MergeSource.of(g).withFile(nvqPaths.get(s)));
            }
            assertEquals(expected, merge(1L << 30, withVectors(nvqSources), 2));
        } finally {
            for (var o : opened) o.close();
            for (Path p : nvqPaths) Files.deleteIfExists(p);
        }
    }

    /** The sources with their vectors given from outside: the first's read ahead, the second's one by one. */
    private static List<MergeSource> withVectors(List<MergeSource> sources) {
        var first = new ListRandomAccessVectorValues(vectors.subList(0, TestSourceScan.FIRST), TestSourceScan.DIM);
        var second = new ListRandomAccessVectorValues(vectors.subList(TestSourceScan.FIRST, N), TestSourceScan.DIM);
        return List.of(sources.get(0).withVectors(new ReadAhead(first)), sources.get(1).withVectors(second));
    }

    private static final class ReadAhead implements BatchedVectorValues {
        private final RandomAccessVectorValues vectors;

        ReadAhead(RandomAccessVectorValues vectors) {
            this.vectors = vectors;
        }

        @Override public int size() { return vectors.size(); }
        @Override public int dimension() { return vectors.dimension(); }
        @Override public VectorFloat<?> getVector(int node) { throw new AssertionError("read one by one"); }
        @Override public boolean isValueShared() { return false; }
        @Override public RandomAccessVectorValues copy() { return this; }
        @Override public VectorCursor openRange(int start, int end) { return VectorAccess.openRange(vectors, start, end); }
        @Override public VectorCursor openSelection(int[] ordinals, int offset, int count) { return VectorAccess.openSelection(vectors, ordinals, offset, count); }
    }

    @Test
    public void codesMoveIntoAnyOrder() {
        var r = new Random(5);
        for (int n : new int[] {1, 2, 7, 1000}) {
            byte[] codes = new byte[n * 3], before;
            r.nextBytes(codes);
            before = codes.clone();
            var order = new ArrayList<Integer>();
            for (int i = 0; i < n; i++) order.add(i);
            java.util.Collections.shuffle(order, r);
            int[] from = order.stream().mapToInt(i -> i).toArray();
            UpperLayers.permute(codes, 3, from);
            for (int i = 0; i < n * 3; i++) assertEquals(before[from[i / 3] * 3 + i % 3], codes[i]);
        }
    }

    /** Writers that announce far more than the bound are held back, let go again, and all finish. */
    @Test
    public void writersWaitForTheDiskAndFinish() throws Exception {
        Path file = Files.createTempFile(work, "flush", "");
        int threads = 4, blocks = 200, size = 64 << 10;
        try (var ch = FileChannel.open(file, StandardOpenOption.WRITE); var flush = new SteadyFlush(file, 4L * size)) {
            var writers = new ArrayList<Thread>();
            var failures = new java.util.concurrent.ConcurrentLinkedQueue<Throwable>();
            for (int t = 0; t < threads; t++) {
                int thread = t;
                var writer = new Thread(() -> {
                    try {
                        for (int b = 0; b < blocks; b++) {
                            flush.handOver(size);
                            ch.write(ByteBuffer.wrap(new byte[size]), (long) (b * threads + thread) * size);
                        }
                    } catch (Throwable e) {
                        failures.add(e);
                    }
                });
                writer.start();
                writers.add(writer);
            }
            for (var w : writers) {
                w.join(20_000);
                assertFalse("a writer is stuck", w.isAlive());
            }
            assertTrue(failures.toString(), failures.isEmpty());
        }
        assertEquals((long) threads * blocks * size, Files.size(file));
        Files.delete(file);
    }
}
