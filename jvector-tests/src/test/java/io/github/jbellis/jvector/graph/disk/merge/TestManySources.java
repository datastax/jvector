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

import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.util.Bits;
import org.junit.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/** Merges of one to many graphs, whole, with nodes left out, and with gaps in their ordinals. */
/** Any number of sources, with nodes left out and gaps. */
public class TestManySources extends MergeChecks {
    @Test
    public void anyNumberOfSources() throws Exception {
        for (int sources : new int[] {1, 2, 3, 4, 8, 16}) check(sources + " sources", parts(0, equal(sources)), null, true);
        check("8 sources, one layer", parts(0, equal(8)), null, false);
    }

    @Test
    public void sourcesOfVeryDifferentSizes() throws Exception {
        check("one source ten times the other", parts(0, 5455, 545), null, true);
        check("one large, several small, one of a node", parts(0, 5000, 600, 300, 99, 1), null, true);
    }

    @Test
    public void nodesLeftOut() throws Exception {
        for (int sources : new int[] {1, 2, 4}) {
            check(sources + " sources, 1 in 10 left out", parts(0, equal(sources)), (s, i) -> i % 10 != 3, true);
            check(sources + " sources, 3 in 4 left out, scattered", parts(0, equal(sources)), (s, i) -> i % 4 == 1, true);
        }
        // where the other sources have few edges to give in place of the lost ones
        check("1 source, 1 in 3 left out", parts(0, N), (s, i) -> i % 3 != 1, true);
        check("10 to 1, 1 in 3 left out", parts(0, 5455, 545), (s, i) -> i % 3 != 1, true);
        check("2 sources, all but a stretch left out", parts(0, equal(2)), (s, i) -> i >= 1000 && i < 1750, true);
        check("4 sources, 3 in 4 left out, one layer", parts(0, equal(4)), (s, i) -> i % 4 == 1, false);
    }

    /** Which nodes are compared with their own source too, by the share of their edges that they lost. */
    @Test
    public void theFewerNodesTheOthersHaveTheFewerEdgesMayBeLost() throws Exception {
        Path small = dir.resolve("small"), large = dir.resolve("large");
        parts(0, 100).get(0).write(small, 16, false, OnDiskGraphIndex.CURRENT_VERSION);
        parts(0, 900).get(0).write(large, 16, false, OnDiskGraphIndex.CURRENT_VERSION);
        try (var open = new OpenGraphs(List.of(small, large)); var disk = new Disk(1)) {
            try (var sources = new MergeSources(disk, open.sources)) {
                // the second output has as many nodes of the one as of the other
                var both = new Selection(sources, List.of(MergeOutput.to(dir), MergeOutput.to(dir).withLiveNodes(1, ordinal -> ordinal % 9 == 0)));
                assertFalse(both.isThinned(0, 0, 8, 8));
                assertTrue(both.isThinned(0, 0, 9, 7));
                assertFalse(both.isThinned(0, 1, 1, 15)); // the small one's share is a tenth
                assertTrue(both.isThinned(0, 1, 2, 14));
                assertFalse(both.isThinned(1, 1, 8, 8));
                assertTrue(both.isThinned(1, 1, 9, 7));
            }
            try (var sources = new MergeSources(disk, open.sources.subList(1, 2))) {
                var one = new Selection(sources, List.of(MergeOutput.to(dir)));
                assertFalse(one.isThinned(0, 0, 0, 16));
                assertTrue(one.isThinned(0, 0, 1, 15));
            }
        }
        Files.delete(small);
        Files.delete(large);
    }

    @Test
    public void wholeSourcesLeftOut() throws Exception {
        check("the first of 3 sources left out", parts(0, equal(3)), (s, i) -> s != 0, true);
        check("all but the last of 3 sources left out", parts(0, equal(3)), (s, i) -> s == 2, true);
        check("a single node kept", parts(0, equal(2)), (s, i) -> s == 1 && i == 77, true);
        check("a dozen nodes kept", parts(0, equal(2)), (s, i) -> i % 500 == 7, true);
    }

    @Test
    public void gapsInTheOrdinals() throws Exception {
        check("3 sources with gaps", parts(9, equal(3)), null, true);
        check("3 sources, a gap at every other ordinal", parts(2, equal(3)), null, true);
        // bits at gaps are set, as a caller that knows of no gaps would leave them
        check("3 sources with gaps, 1 in 5 left out", parts(9, equal(3)), (s, i) -> i % 5 != 0, true);
    }

    @Test
    public void nothingToMergeIsRefused() throws Exception {
        Path path = dir.resolve("part"), out = dir.resolve("merged"), work = Files.createDirectory(dir.resolve("work"));
        parts(0, 500).get(0).write(path, 16, true, OnDiskGraphIndex.CURRENT_VERSION);
        try (var open = new OpenGraphs(List.of(path));
             var merger = GraphMerger.builder(SIMILARITY).source(open.sources.get(0)).workDirectory(work).memoryLimit(1L << 30).build()) {
            assertThrows(IllegalArgumentException.class, () -> merger.merge(MergeOutput.to(out).withLiveNodes(0, Bits.NONE)));
            assertThrows(IllegalArgumentException.class, () -> merger.merge(MergeOutput.to(out).withLiveNodes(1, Bits.ALL)));
        }
        Files.deleteIfExists(out);
        Files.delete(path);
        Files.delete(work);
    }
}
