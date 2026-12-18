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

package io.github.jbellis.jvector.graph.disk;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.TestVectorGraph;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.Assert.*;

/**
 * {@link AbstractGraphIndexWriter#sequentialMapper} renumbers without the ~349M-entry limit of the hash map that
 * {@link AbstractGraphIndexWriter#sequentialRenumbering} returns (#621): identity without holes, arrays for a dense
 * graph, hash maps only for a sparse one.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestSequentialMapper extends RandomizedTest {
    private static final int SIZE = 100;

    private Path testDirectory;

    @Before
    public void setup() throws IOException {
        testDirectory = Files.createTempDirectory(getClass().getSimpleName());
    }

    @After
    public void tearDown() {
        TestUtil.deleteQuietly(testDirectory);
    }

    /** A graph of SIZE nodes with the given ones deleted and cleaned up. */
    private static ImmutableGraphIndex graphWithout(List<Integer> deleted) {
        var ravv = new TestVectorGraph.CircularFloatVectorValues(SIZE);
        var builder = new GraphIndexBuilder(ravv, VectorSimilarityFunction.COSINE, 4, 20, 1.0f, 1.0f, false);
        var graph = TestUtil.buildSequentially(builder, ravv);
        for (int node : deleted) builder.markNodeDeleted(node);
        builder.cleanup();
        return graph;
    }

    /** Every remaining node, in order, maps to the next new ordinal, both ways; deleted ones map to nothing. */
    @SuppressWarnings("deprecation")
    private static void assertSequential(ImmutableGraphIndex graph, OrdinalMapper mapper) {
        Map<Integer, Integer> expected = OnDiskGraphIndexWriter.sequentialRenumbering(graph);
        assertEquals(expected.size() - 1, mapper.maxOrdinal());
        for (int old = 0; old < SIZE; old++) {
            Integer newOrdinal = expected.get(old);
            if (newOrdinal == null) continue;
            assertEquals(newOrdinal.intValue(), mapper.oldToNew(old));
            assertEquals(old, mapper.newToOld(newOrdinal));
        }
    }

    @Test
    public void aGraphWithoutHolesGetsTheIdentityMapper() {
        var graph = graphWithout(List.of());
        var mapper = OnDiskGraphIndexWriter.sequentialMapper(graph);
        assertTrue(mapper instanceof OrdinalMapper.IdentityMapper);
        assertSequential(graph, mapper);
    }

    @Test
    public void aDenseGraphWithHolesIsMappedByArrays() {
        var graph = graphWithout(List.of(0, 17, 50, 99));
        var mapper = OnDiskGraphIndexWriter.sequentialMapper(graph);
        assertTrue(mapper instanceof OrdinalMapper.DenseOrdinalMapper);
        assertSequential(graph, mapper);
        assertEquals(OrdinalMapper.OMITTED, mapper.oldToNew(17));
    }

    @Test
    public void aSparseGraphIsMappedByHashMaps() {
        // 10 of 100 ordinals left: fewer than one node per eight ordinals
        var deleted = new ArrayList<Integer>();
        for (int i = 0; i < SIZE; i++) if (i % 10 != 3) deleted.add(i);
        var graph = graphWithout(deleted);
        var mapper = OnDiskGraphIndexWriter.sequentialMapper(graph);
        assertTrue(mapper instanceof OrdinalMapper.SparseOrdinalMapper);
        assertSequential(graph, mapper);
        assertEquals(OrdinalMapper.OMITTED, mapper.oldToNew(4));
    }

    @Test
    public void mappersKeepTheLargestNewOrdinalAndReportMissingOnes() {
        for (OrdinalMapper.MutableOrdinalMapper mapper
                : List.of(new OrdinalMapper.SparseOrdinalMapper(), new OrdinalMapper.DenseOrdinalMapper(10, 3))) {
            assertEquals(-1, mapper.maxOrdinal());
            mapper.set(9, 2);
            mapper.set(4, 0);
            assertEquals(2, mapper.maxOrdinal());
            assertEquals(0, mapper.oldToNew(4));
            assertEquals(4, mapper.newToOld(0));
            assertEquals(OrdinalMapper.OMITTED, mapper.oldToNew(5));
            assertEquals(OrdinalMapper.OMITTED, mapper.newToOld(1));
        }
    }

    /** The writer's default renumbering (no mapper given) closes the holes on disk. */
    @Test
    public void writingWithoutAMapperRenumbersSequentially() throws IOException {
        var graph = graphWithout(List.of(0, 17, 50, 99));
        var ravv = new TestVectorGraph.CircularFloatVectorValues(SIZE);
        var path = testDirectory.resolve("renumbered");
        OnDiskGraphIndex.write(graph, ravv, path);
        try (var readerSupplier = new SimpleMappedReader.Supplier(path.toAbsolutePath());
             var onDiskGraph = OnDiskGraphIndex.load(readerSupplier);
             var view = onDiskGraph.getView()) {
            assertEquals(SIZE - 4, onDiskGraph.size(0));
            assertEquals(SIZE - 4, view.getIdUpperBound());
            // new ordinal 16 is old ordinal 18: 0 and 17 were deleted before it
            assertEquals(ravv.getVector(18), view.getVector(16));
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }
}
