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
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/**
 * Merges graphs that JVector 4.0.0-rc.8 wrote, and graphs that are a part of a larger file. The old ones, in the
 * resources, are of formats 2 and 3, with and without gaps: later releases refuse to write gaps in those formats, which do
 * not record the largest ordinal.
 */
public class TestOldGraphs {
    private static final int DIM = 4, N = 120;
    private static final VectorSimilarityFunction SIMILARITY = VectorSimilarityFunction.EUCLIDEAN;
    private Path dir, work;

    @Before
    public void makeDirectories() throws IOException {
        dir = Files.createTempDirectory("old");
        work = Files.createDirectory(dir.resolve("work"));
    }

    @After
    public void deleteDirectories() throws IOException {
        Files.delete(work); // fails unless the merge cleaned up
        try (var files = Files.list(dir)) {
            for (Path p : (Iterable<Path>) files::iterator) Files.delete(p);
        }
        Files.delete(dir);
    }

    /** The vectors of every graph here, in the order of their ordinals. */
    private static VectorFloat<?> vector(int i) {
        return VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(new float[] {i / 10f, i * i % 97 / 10f, i % 7 / 10f, 0.1f});
    }

    /** Their ordinals: with gaps, all but those that end in 4. */
    private static int[] ordinals(boolean gaps) {
        int[] ordinals = new int[N];
        for (int i = 0, at = 0; i < N; i++, at++) {
            if (gaps && at % 10 == 4) at++;
            ordinals[i] = at;
        }
        return ordinals;
    }

    private static byte[] old(String name) throws IOException {
        try (var in = TestOldGraphs.class.getResourceAsStream("/graphs-4.0.0-rc.8/" + name)) {
            return in.readAllBytes();
        }
    }

    /** Those with gaps, then those without. After as many records as there are nodes, "gaps" has a node and "gap-next" a gap. */
    private static final List<String> OLD = List.of("v2-gaps", "v3-gaps", "v2-gap-next", "v3-gap-next", "v2", "v3");

    /** A graph that is a part of a file: how many of the vectors it has, and at which ordinals. */
    private static final class Part {
        final Path file;
        final long offset;
        final int nodes;
        final int[] ordinals;

        Part(Path file, long offset, int nodes, boolean gaps) {
            this.file = file;
            this.offset = offset;
            this.nodes = nodes;
            this.ordinals = ordinals(gaps);
        }

        /** Of the old graph {@code name}. */
        Part(Path file, long offset, String name) {
            this(file, offset, name.endsWith("next") ? 114 : N, name.contains("gap"));
        }
    }

    /** Merges the graphs, leaving out each one's last node, and checks that every other node is there, with its vector. */
    private void check(boolean direct, Part... parts) throws IOException {
        Path out = dir.resolve("merged");
        var closers = new ArrayList<AutoCloseable>();
        try {
            var sources = new ArrayList<MergeSource>();
            for (var part : parts) {
                var rs = ReaderSupplierFactory.open(part.file);
                closers.add(rs);
                var source = MergeSource.of(OnDiskGraphIndex.load(rs, part.offset, false));
                sources.add(direct ? source.withFile(part.file) : source);
            }
            var builder = GraphMerger.builder(SIMILARITY).workDirectory(work).memoryLimit(1L << 30);
            for (var source : sources) builder.source(source);
            var output = MergeOutput.to(out);
            int nodes = 0;
            for (int s = 0; s < parts.length; s++) {
                int last = parts[s].ordinals[parts[s].nodes - 1];
                output = output.withLiveNodes(s, ordinal -> ordinal != last);
                nodes += parts[s].nodes - 1;
            }
            MergeResult result;
            try (var merger = builder.build()) {
                result = merger.merge(output).get(0);
            }
            assertEquals(nodes, result.nodes());
            try (var rs = ReaderSupplierFactory.open(out); var graph = OnDiskGraphIndex.load(rs); var view = graph.getView()) {
                assertEquals(nodes, graph.size(0));
                for (int s = 0, next = 0; s < parts.length; s++) {
                    for (int i = 0; i < parts[s].nodes; i++) {
                        int merged = result.ordinals(s).oldToNew(parts[s].ordinals[i]);
                        if (i == parts[s].nodes - 1) {
                            assertEquals(OrdinalMapper.OMITTED, merged);
                        } else {
                            assertEquals(next++, merged);
                            assertEquals(vector(i), view.getVector(merged));
                        }
                    }
                }
            }
        } finally {
            for (var c : closers) try { c.close(); } catch (Exception e) { throw new AssertionError(e); }
            Files.deleteIfExists(out);
        }
    }

    @Test
    public void gapsThatTheFormatDoesNotRecord() throws IOException {
        var parts = new ArrayList<Part>();
        for (String name : OLD) {
            Path file = Files.write(dir.resolve(name), old(name));
            var part = new Part(file, 0, name);
            // what the merger is to see through: the graph takes its number of nodes for the end of its ordinals
            try (var rs = ReaderSupplierFactory.open(file)) { assertEquals(part.nodes, OnDiskGraphIndex.load(rs).getIdUpperBound()); }
            parts.add(part);
        }
        for (boolean direct : new boolean[] {true, false}) {
            for (var part : parts) check(direct, part);
            check(direct, parts.toArray(new Part[0]));
        }
    }

    /** Whatever follows a graph in its file, be it like the record of a gap or of the next node, is not taken for a part of it. */
    @Test
    public void bytesAfterAnOldGraph() throws IOException {
        for (String name : OLD) {
            byte[] graph = old(name);
            for (int after : new int[] {-1, N, 0}) {
                var buffer = ByteBuffer.allocate(100 + graph.length + 4096).position(100).put(graph);
                while (buffer.hasRemaining()) buffer.putInt(after);
                Path file = Files.write(dir.resolve("part"), buffer.array());
                for (boolean direct : new boolean[] {true, false}) check(direct, new Part(file, 100, name));
            }
        }
    }

    /** Several graphs in one file, as a segmented store keeps them, in every format that is still written. */
    @Test
    public void partsOfAFile() throws IOException {
        var vectors = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < N; i++) vectors.add(vector(i));
        var ravv = new ListRandomAccessVectorValues(vectors, DIM);
        for (int version = 2; version <= OnDiskGraphIndex.CURRENT_VERSION; version++) {
            boolean gaps = version >= 4;
            int[] ordinals = ordinals(gaps);
            var map = new HashMap<Integer, Integer>();
            for (int i = 0; i < N; i++) map.put(i, ordinals[i]);
            Path file = dir.resolve("parts" + version);
            Files.write(file, new byte[4097]);
            var parts = new Part[2];
            for (int p = 0; p < parts.length; p++) {
                parts[p] = new Part(file, Files.size(file), N, gaps);
                try (var builder = new GraphIndexBuilder(ravv, SIMILARITY, 8, 40, 1.2f, 1.2f, version >= 4);
                     var writer = new OnDiskGraphIndexWriter.Builder(builder.build(ravv), file).withStartOffset(parts[p].offset)
                             .withVersion(version).withMapper(new OrdinalMapper.MapMapper(map)).with(new InlineVectors(DIM)).build()) {
                    writer.write(Feature.singleStateFactory(FeatureId.INLINE_VECTORS, i -> new InlineVectors.State(vectors.get(i))));
                }
            }
            for (boolean direct : new boolean[] {true, false}) check(direct, parts);
        }
    }

    /** An old graph with a node's record overwritten: its nodes cannot all be found. */
    @Test
    public void aDamagedOldGraphIsRefused() throws IOException {
        byte[] graph = old("v3-gaps");
        int record = Integer.BYTES * (2 + 8 + DIM), first = graph.length - 133 * record; // ordinals 0 to 132
        Arrays.fill(graph, first + 50 * record, first + 50 * record + 4, (byte) 0x11);
        Path file = Files.write(dir.resolve("damaged"), graph);
        var e = assertThrows(IllegalArgumentException.class, () -> check(true, new Part(file, 0, N, true)));
        assertTrue(e.getMessage(), e.getMessage().contains("damaged"));
    }
}
