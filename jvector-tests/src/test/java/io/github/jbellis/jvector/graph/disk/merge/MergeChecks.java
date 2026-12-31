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
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.After;
import org.junit.Before;
import org.junit.BeforeClass;

import java.io.DataInputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.stream.IntStream;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/** Merges graphs in the ways its subclasses test, and checks each output against a graph built of the same vectors. */
abstract class MergeChecks {
    static final VectorSimilarityFunction SIMILARITY = VectorSimilarityFunction.DOT_PRODUCT;
    static final int DIM = 32, N = 6000, QUERIES = 300;
    static List<VectorFloat<?>> vectors, queries;
    Path dir;

    private static List<VectorFloat<?>> vectors(int n, long seed) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        Random centersOf = new Random(3), r = new Random(seed);
        float[][] centers = new float[40][DIM];
        for (float[] c : centers) for (int d = 0; d < DIM; d++) c[d] = (float) centersOf.nextGaussian();
        var out = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < n; i++) {
            float[] v = new float[DIM], c = centers[r.nextInt(centers.length)];
            for (int d = 0; d < DIM; d++) v[d] = c[d] + 0.6f * (float) r.nextGaussian();
            var vector = vts.createFloatVector(v);
            VectorUtil.l2normalize(vector);
            out.add(vector);
        }
        return out;
    }

    @BeforeClass
    public static void setUp() throws Exception {
        vectors = vectors(N, 7);
        queries = vectors(QUERIES, 99);
    }

    @Before
    public void makeDirectory() throws Exception {
        dir = Files.createTempDirectory("sources");
    }

    @After
    public void deleteDirectory() throws Exception {
        Files.delete(dir); // fails unless the test cleaned up
    }

    /** One source's vectors, and at which of its ordinals they are; the other ordinals are gaps. */
    static final class Part {
        final List<VectorFloat<?>> vectors;
        final int[] ordinals;
        final int bound;

        Part(List<VectorFloat<?>> vectors, int everyGap) {
            this.vectors = vectors;
            ordinals = new int[vectors.size()];
            int at = 0;
            for (int i = 0; i < ordinals.length; i++, at++) {
                if (everyGap > 0 && at % everyGap == 0) at++;
                ordinals[i] = at;
            }
            bound = at;
        }

        void write(Path path, int degree, boolean layers, int version) throws Exception {
            var ravv = new ListRandomAccessVectorValues(vectors, DIM);
            var map = new HashMap<Integer, Integer>();
            for (int i = 0; i < ordinals.length; i++) map.put(i, ordinals[i]);
            try (var b = new GraphIndexBuilder(ravv, SIMILARITY, degree, 60, 1.2f, 1.2f, layers);
                 var w = new OnDiskGraphIndexWriter.Builder(b.build(ravv), path).withMapper(new OrdinalMapper.MapMapper(map)).with(new InlineVectors(DIM)).withVersion(version).build()) {
                w.write(Feature.singleStateFactory(FeatureId.INLINE_VECTORS, i -> new InlineVectors.State(vectors.get(i))));
            }
        }
    }

    static List<Part> parts(int gapEvery, int... sizes) {
        var parts = new ArrayList<Part>();
        int from = 0;
        for (int size : sizes) parts.add(new Part(vectors.subList(from, from += size), gapEvery));
        return parts;
    }

    static int[] equal(int sources) {
        int[] sizes = new int[sources];
        for (int s = 0; s < sources; s++) sizes[s] = N * (s + 1) / sources - N * s / sources;
        return sizes;
    }

    static double recall(OnDiskGraphIndex g, List<VectorFloat<?>> of) throws Exception {
        try (var view = g.getView()) {
            int hits = 0, k = Math.min(10, of.size());
            for (var q : queries) {
                double[] scores = of.stream().mapToDouble(v -> v == null ? -1 : SIMILARITY.compare(q, v)).toArray();
                double last = Arrays.stream(scores).sorted().skip(scores.length - k).findFirst().getAsDouble();
                for (var node : GraphSearcher.search(q, k, k, view, SIMILARITY, g, Bits.ALL).getNodes()) if (scores[node.node] >= last) hits++;
            }
            return hits / (double) (k * queries.size());
        }
    }

    /** The format version by the file's first bytes: 2 has no magic number, the later ones follow it with theirs. */
    static int versionOf(Path path) throws Exception {
        try (var in = new DataInputStream(Files.newInputStream(path))) {
            return in.readInt() == 0xFFFF0D61 ? in.readInt() : 2;
        }
    }

    interface Keep {
        int UNCHOSEN = -2;

        boolean keeps(int source, int ordinal);

        /** The output's ordinal for the source's, or UNCHOSEN for all if the merger is to give them. */
        default int ordinal(int source, int ordinal) {
            return UNCHOSEN;
        }
    }

    /** Merges the parts' nodes that {@code selection} keeps, and checks the graph against one built of the same vectors. */
    void check(String what, List<Part> parts, Keep selection, boolean layers) throws Exception {
        int[] versions = new int[parts.size()];
        Arrays.fill(versions, OnDiskGraphIndex.CURRENT_VERSION);
        check(what, parts, versions, OnDiskGraphIndex.CURRENT_VERSION, selection, layers);
    }

    void check(String what, List<Part> parts, int[] versions, int version, Keep selection, boolean layers) throws Exception {
        check(what, parts, versions, new int[] {version}, Collections.singletonList(selection), layers);
    }

    /**
     * @param versions    the format version of each part's file
     * @param outVersions the format version of each output
     * @param selections  the nodes of each output, or null for all
     */
    void check(String what, List<Part> parts, int[] versions, int[] outVersions, List<Keep> selections, boolean layers) throws Exception {
        var paths = new ArrayList<Path>();
        Path work = Files.createDirectory(dir.resolve("work"));
        for (int s = 0; s < parts.size(); s++) {
            paths.add(dir.resolve("part" + s));
            parts.get(s).write(paths.get(s), 16, layers, versions[s]);
            assertEquals(what, versions[s], versionOf(paths.get(s)));
        }
        var outputs = new MergeOutput[selections.size()];
        List<MergeResult> results;
        try (var open = new OpenGraphs(paths)) {
            var builder = GraphMerger.builder(SIMILARITY).workDirectory(work);
            for (var source : open.sources) builder.source(source);
            for (int o = 0; o < outputs.length; o++) {
                outputs[o] = MergeOutput.to(dir.resolve("merged" + o)).withFormatVersion(outVersions[o]);
                var selection = selections.get(o);
                for (int s = 0; s < parts.size(); s++) {
                    int source = s;
                    if (selection != null) outputs[o] = outputs[o].withLiveNodes(s, ordinal -> selection.keeps(source, ordinal));
                    if (selection != null && selection.ordinal(s, 0) != Keep.UNCHOSEN) outputs[o] = outputs[o].withOrdinals(s, ordinal -> selection.ordinal(source, ordinal));
                }
            }
            passes.clear();
            try (var merger = builder.memoryLimit(onePass ? builder.minimumMemory(outputs) : builder.minimumMemory()).monitor(new MergeMonitor() {
                @Override public void progress(String stage, long done, long total) { if (stage.equals("train")) passes.add(total); }
            }).build()) {
                results = merger.merge(outputs);
            }
        }
        for (int o = 0; o < outputs.length; o++) {
            checkOutput(outputs.length == 1 ? what : what + ", output " + o, parts, outVersions[o], selections.get(o), layers, outputs[o].file, results.get(o));
        }
        for (Path p : paths) Files.delete(p);
        Files.delete(work);
    }

    /** Whether the merges get the least memory that makes the outputs in one pass, or that makes any one; and for each pass of the last merge, how many nodes went into it. */
    boolean onePass = true;
    final List<Long> passes = new ArrayList<>();

    void checkOutput(String what, List<Part> parts, int version, Keep selection, boolean layers, Path out, MergeResult result) throws Exception {
        Path whole = dir.resolve("whole");
        List<VectorFloat<?>> kept = new ArrayList<>(), byOrdinal = new ArrayList<>();
        for (int s = 0; s < parts.size(); s++) {
            var part = parts.get(s);
            var mapper = result.ordinals(s);
            for (int i = 0; i < part.ordinals.length; i++) {
                int ordinal = part.ordinals[i];
                if (selection != null && !selection.keeps(s, ordinal)) {
                    assertEquals(OrdinalMapper.OMITTED, mapper.oldToNew(ordinal));
                    continue;
                }
                int chosen = selection == null ? Keep.UNCHOSEN : selection.ordinal(s, ordinal), expected = chosen == Keep.UNCHOSEN ? kept.size() : chosen;
                assertEquals(what, expected, mapper.oldToNew(ordinal));
                assertEquals(ordinal, mapper.newToOld(expected));
                kept.add(part.vectors.get(i));
                while (byOrdinal.size() <= expected) byOrdinal.add(null); // gaps, unless filled later
                assertEquals(null, byOrdinal.set(expected, part.vectors.get(i)));
            }
        }
        assertEquals(what, kept.size(), result.nodes());
        assertEquals(what, version, versionOf(out));
        var ravv = new ListRandomAccessVectorValues(kept, DIM);
        try (var b = new GraphIndexBuilder(ravv, SIMILARITY, 16, 60, 1.2f, 1.2f, layers)) {
            OnDiskGraphIndex.write(b.build(ravv), ravv, whole);
        }
        try (var rs = ReaderSupplierFactory.open(out); var g = OnDiskGraphIndex.load(rs); var view = g.getView();
             var wholeRs = ReaderSupplierFactory.open(whole); var built = OnDiskGraphIndex.load(wholeRs)) {
            assertEquals(what, kept.size(), g.size(0));
            assertEquals(what, byOrdinal.size(), g.getIdUpperBound());
            for (int i = 0; i < byOrdinal.size(); i++) {
                assertEquals(what, byOrdinal.get(i) == null ? -1 : i, view.storedOrdinal(i));
                if (byOrdinal.get(i) != null) assertEquals(what, byOrdinal.get(i), view.getVector(i));
            }
            for (int level = 0; level <= g.getMaxLevel(); level++) {
                var nodes = new BitSet();
                for (var it = g.getNodes(level); it.hasNext(); ) nodes.set(it.nextInt());
                assertEquals(g.size(level), nodes.cardinality());
                var reached = new BitSet();
                var queue = new ArrayDeque<>(List.of(view.entryNode().node));
                reached.set(view.entryNode().node);
                while (!queue.isEmpty()) {
                    int u = queue.remove();
                    var targets = new HashSet<Integer>();
                    for (var it = view.getNeighborsIterator(level, u); it.hasNext(); ) {
                        int v = it.nextInt();
                        assertTrue(what + ": an edge to itself, twice, or to a node that is not there", v != u && targets.add(v) && nodes.get(v));
                        if (!reached.get(v)) queue.add(v);
                        reached.set(v);
                    }
                    assertTrue(targets.size() <= g.getDegree(level));
                }
                assertEquals(what + ", layer " + level, nodes, reached);
            }
            double merged = recall(g, byOrdinal), fresh = recall(built, kept);
            System.out.printf("SOURCES %-52s %5d nodes, %d layers: recall %.3f merged, %.3f built%n", what, kept.size(), g.getMaxLevel() + 1, merged, fresh);
            assertTrue(what + ": " + merged + " against " + fresh, merged >= fresh - 0.02);
        }
        Files.delete(out);
        Files.delete(whole);
    }

    /** Merges into several outputs in the current format, in one pass. */
    void checkAll(String what, List<Part> parts, Keep... outputs) throws Exception {
        int[] versions = new int[parts.size()], outVersions = new int[outputs.length];
        Arrays.fill(versions, OnDiskGraphIndex.CURRENT_VERSION);
        Arrays.fill(outVersions, OnDiskGraphIndex.CURRENT_VERSION);
        check(what, parts, versions, outVersions, List.of(outputs), true);
        assertEquals(what + ": passes", 1, passes.size());
    }

    /** {@code outputs} outputs of a stretch of each source, of equal size. */
    static Keep[] stretches(int sources, int outputs) {
        int size = N / sources + 1;
        return IntStream.range(0, outputs).mapToObj(o -> (Keep) (s, i) -> (long) i * outputs / size == o).toArray(Keep[]::new);
    }

}
