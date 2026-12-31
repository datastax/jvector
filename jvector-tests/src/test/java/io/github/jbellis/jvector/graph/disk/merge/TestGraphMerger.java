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
import io.github.jbellis.jvector.graph.disk.AbstractGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.After;
import org.junit.AfterClass;
import org.junit.Before;
import org.junit.BeforeClass;
import org.junit.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.function.IntFunction;
import java.util.stream.IntStream;

import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.ALL;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.DIM;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.FIRST;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.N;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.sources;
import static io.github.jbellis.jvector.graph.disk.merge.TestSourceScan.vectors;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/** What {@link GraphMerger} promises its callers. */
public class TestGraphMerger {
    private static final VectorSimilarityFunction SIMILARITY = VectorSimilarityFunction.DOT_PRODUCT;
    private Path dir, work;

    @BeforeClass
    public static void setUp() throws Exception {
        TestSourceScan.buildSources();
    }

    @AfterClass
    public static void tearDown() throws Exception {
        TestSourceScan.deleteSources();
    }

    @Before
    public void makeDirectories() throws Exception {
        dir = Files.createTempDirectory("merger");
        work = Files.createDirectory(dir.resolve("work"));
    }

    @After
    public void deleteDirectories() throws Exception {
        Files.delete(work); // fails unless every merge cleaned up
        try (var files = Files.list(dir)) {
            for (Path p : (Iterable<Path>) files::iterator) Files.delete(p);
        }
        Files.delete(dir);
    }

    private GraphMerger.Builder builder(MergeSource... of) {
        var b = GraphMerger.builder(SIMILARITY).workDirectory(work).memoryLimit(1L << 30);
        for (var s : of) b.source(s);
        return b;
    }

    private GraphMerger.Builder builder() {
        return builder(sources.get(0), sources.get(1));
    }

    /** That the file holds all vectors, in order, and that searches find what is nearest. */
    private static void check(Path file) throws IOException {
        try (var rs = ReaderSupplierFactory.open(file); var g = OnDiskGraphIndex.load(rs); var view = g.getView()) {
            assertEquals(N, g.size(0));
            for (int i = 0; i < N; i += 7) assertEquals(vectors.get(i), view.getVector(i));
            int hits = 0, queries = 0;
            for (int q = 3; q < N; q += 61, queries++) {
                var query = vectors.get(q);
                double[] scores = IntStream.range(0, N).mapToDouble(i -> SIMILARITY.compare(query, vectors.get(i))).toArray();
                double tenth = Arrays.stream(scores).sorted().skip(N - 10).findFirst().getAsDouble();
                for (var node : GraphSearcher.search(query, 10, 50, view, SIMILARITY, g, Bits.ALL).getNodes()) if (scores[node.node] >= tenth) hits++;
            }
            assertTrue("found " + hits + " of " + 10 * queries, hits >= 9.5 * queries);
        }
    }

    @Test
    public void mergesAndSaysWhatItWrote() throws Exception {
        Path file = dir.resolve("merged");
        Files.write(file, new byte[20_000_000]); // longer than the graph, and replaced
        MergeResult result;
        try (var merger = builder().build()) {
            result = merger.merge(MergeOutput.to(file)).get(0);
        }
        check(file);
        assertEquals(N, result.nodes());
        Path again = dir.resolve("again"); // as JVector's own writer writes the same graph
        try (var rs = ReaderSupplierFactory.open(file); var g = OnDiskGraphIndex.load(rs)) {
            try (var writer = new OnDiskGraphIndexWriter.Builder(g, again).with(new InlineVectors(DIM)).build()) {
                writer.write(Feature.singleStateFactory(FeatureId.INLINE_VECTORS, i -> new InlineVectors.State(vectors.get(i))));
            }
        }
        assertArrayEquals(Files.readAllBytes(again), Files.readAllBytes(file));
        assertEquals(Files.size(again), result.graphBytes());
        var first = result.ordinals(0);
        var second = result.ordinals(1);
        assertEquals(N - 1, first.maxOrdinal());
        assertEquals(0, first.oldToNew(0));
        assertEquals(FIRST, second.oldToNew(0));
        assertEquals(N - FIRST - 1, second.newToOld(N - 1));
        assertEquals(FIRST - 1, first.newToOld(FIRST - 1));
        assertEquals(OrdinalMapper.OMITTED, first.newToOld(FIRST));
        assertEquals(OrdinalMapper.OMITTED, second.newToOld(FIRST - 1));
        for (var s : sources) assertTrue("the sources stay open", s.graph.getView().getNeighborsIterator(0, 1).size() > 0);
    }

    @Test
    public void theLeastMemoryIsEnough() throws Exception {
        long least = builder().minimumMemory();
        assertThrows(IllegalArgumentException.class, () -> builder().memoryLimit(least - 1).build());
        Path file = dir.resolve("merged");
        try (var merger = builder().memoryLimit(least).build()) {
            merger.merge(MergeOutput.to(file));
        }
        check(file);
    }

    /** Several graphs in one file among other bytes, read from the file or as they were loaded. */
    @Test
    public void graphsMayBePartsOfAFile() throws Exception {
        Path container = dir.resolve("container");
        long[] offsets = {100, 0};
        Files.write(container, new byte[100]);
        for (int s = 0; s < 2; s++) {
            int base = s == 0 ? 0 : FIRST;
            if (s == 1) offsets[1] = Files.size(container) + 24;
            try (var writer = new OnDiskGraphIndexWriter.Builder(sources.get(s).graph, container).withStartOffset(offsets[s]).with(new InlineVectors(DIM)).build()) {
                writer.write(Feature.singleStateFactory(FeatureId.INLINE_VECTORS, i -> new InlineVectors.State(vectors.get(base + i))));
            }
        }
        try (var rs = ReaderSupplierFactory.open(container);
             var a = OnDiskGraphIndex.load(rs, offsets[0], false); var b = OnDiskGraphIndex.load(rs, offsets[1], false)) {
            for (boolean fromFile : new boolean[] {true, false}) {
                var first = MergeSource.of(a);
                var second = MergeSource.of(b);
                if (fromFile) {
                    first = first.withFile(container);
                    second = second.withFile(container);
                }
                Path file = dir.resolve("merged");
                try (var merger = builder(first, second).build()) {
                    merger.merge(MergeOutput.to(file));
                }
                check(file);
            }
        }
    }

    @Test
    public void oneMergerServesManyCallers() throws Exception {
        var files = IntStream.range(0, 3).mapToObj(i -> dir.resolve("merged" + i)).toArray(Path[]::new);
        try (var merger = builder().build()) {
            var failures = new java.util.concurrent.ConcurrentLinkedQueue<Throwable>();
            var other = new Thread(() -> {
                try {
                    merger.merge(MergeOutput.to(files[2]));
                } catch (Throwable e) {
                    failures.add(e);
                }
            });
            other.start();
            assertEquals(2, merger.merge(MergeOutput.to(files[0]), MergeOutput.to(files[1])).size());
            other.join();
            assertTrue(failures.toString(), failures.isEmpty());
            merger.close();
            assertThrows(IllegalStateException.class, () -> merger.merge(MergeOutput.to(files[0])));
        }
        for (Path file : files) check(file);
    }

    @Test
    public void theMonitorHearsOfEveryStage() throws Exception {
        var stages = new LinkedHashSet<String>();
        try (var merger = builder().monitor(new MergeMonitor() {
            @Override
            public void progress(String stage, long done, long total) {
                assertTrue(done <= total && total == N);
                if (done == total) assertTrue("a stage ends once", stages.add(stage));
            }
        }).build()) {
            merger.merge(MergeOutput.to(dir.resolve("merged")));
        }
        assertTrue(stages.toString(), stages.containsAll(List.of("train", "prune", "reconcile", "reconnect", "write")));
    }

    private static void refused(String why, GraphMerger.Builder builder) {
        var e = assertThrows(why, IllegalArgumentException.class, builder::build);
        assertTrue(e.getMessage(), e.getMessage().contains(why));
    }

    @Test
    public void missingAndWrongSettingsAreRefused() {
        var a = sources.get(0);
        var b = sources.get(1);
        refused("no working directory", GraphMerger.builder(SIMILARITY).memoryLimit(1L << 30).source(a).source(b));
        refused("not a directory", builder().workDirectory(dir.resolve("absent")));
        refused("no memory limit", GraphMerger.builder(SIMILARITY).workDirectory(work).source(a).source(b));
        refused("alpha", builder().alpha(0.9f));
        refused("alpha", builder().alpha(Float.NaN));
        refused("no sources", builder(new MergeSource[0]));
    }

    @Test
    public void vectorsThatDoNotFitTheGraphAreRefused() {
        var few = new ListRandomAccessVectorValues(vectors.subList(0, 10), DIM);
        refused("source 1: 10 vectors", builder(sources.get(0), sources.get(1).withVectors(few)));
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var narrow = new ListRandomAccessVectorValues(List.of(vts.createFloatVector(new float[4])), 4);
        refused("dimension 4", builder(sources.get(0), sources.get(1).withVectors(narrow)));
    }

    @Test
    public void aFileThatDoesNotHoldTheGraphIsRefused() throws Exception {
        var b = sources.get(1);
        refused("does not hold this graph", builder(sources.get(0), b.withFile(TestSourceScan.paths.get(0))));
        Path small = dir.resolve("small");
        Files.write(small, new byte[10]);
        refused("does not hold this graph", builder(sources.get(0), b.withFile(small)));
        assertThrows(IOException.class, () -> builder(sources.get(0), b.withFile(dir.resolve("absent"))).build());
    }

    /** Writes the second source with other features or ordinals, and expects a merge with it to be refused. */
    private void refusedAs(String why, AbstractGraphIndexWriter.Builder<?, ?> writer, EnumMap<FeatureId, IntFunction<Feature.State>> states, Path file) throws Exception {
        try (var w = writer.build()) {
            w.write(states);
        }
        try (var open = new OpenGraphs(List.of(file))) {
            refused(why, builder(sources.get(0), open.sources.get(0)));
        }
    }

    @Test
    public void graphsThatCannotBeMergedAreRefused() throws Exception {
        var graph = sources.get(1).graph;
        var mine = new ListRandomAccessVectorValues(vectors.subList(FIRST, N), DIM);
        Path file = dir.resolve("other");
        EnumMap<FeatureId, IntFunction<Feature.State>> inline = Feature.singleStateFactory(FeatureId.INLINE_VECTORS, i -> new InlineVectors.State(mine.getVector(i)));

        var nvq = NVQuantization.create(VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(DIM), 2);
        refusedAs("not full-precision vectors", new OnDiskGraphIndexWriter.Builder(graph, file).with(new NVQ(nvq)),
                  Feature.singleStateFactory(FeatureId.NVQ_VECTORS, i -> new NVQ.State(nvq.encode(mine.getVector(i)))), file);
        Files.delete(file);

        var pq = ProductQuantization.compute(mine, 8, 256, false);
        var codes = (PQVectors) pq.encodeAll(mine);
        try (var view = graph.getView()) {
            inline.put(FeatureId.FUSED_PQ, i -> new FusedPQ.State(view, codes, i));
            refusedAs("fused", new OnDiskGraphIndexWriter.Builder(graph, file).with(new InlineVectors(DIM)).with(new FusedPQ(graph.getDegree(0), pq)), inline, file);
        }
        Files.delete(file);

        var halves = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < 100; i++) halves.add(vectors.get(i).copy());
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        for (int i = 0; i < halves.size(); i++) {
            var half = vts.createFloatVector(DIM / 2);
            half.copyFrom(halves.get(i), 0, 0, DIM / 2);
            halves.set(i, half);
        }
        var ravv = new ListRandomAccessVectorValues(halves, DIM / 2);
        try (var b = new GraphIndexBuilder(ravv, SIMILARITY, 16, 60, 1.2f, 1.2f, true)) {
            OnDiskGraphIndex.write(b.build(ravv), ravv, file);
        }
        try (var open = new OpenGraphs(List.of(file))) {
            refused("source 1: the dimension", builder(sources.get(0), open.sources.get(0)));
        }

        refused("built for DOT_PRODUCT", GraphMerger.builder(VectorSimilarityFunction.EUCLIDEAN).workDirectory(work).memoryLimit(1L << 30)
                .source(sources.get(0)).source(sources.get(1)));
    }
}
