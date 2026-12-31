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
import org.junit.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/** Every on-disk format version as input and as output. */
public class TestFormats extends MergeChecks {
    private static final int[] FORMATS = {2, 3, 4, 5, 6, 7};

    /** Sources in every format at once, with nodes left out, into every format. */
    @Test
    public void everyFormatIntoEveryFormat() throws Exception {
        assertEquals("add the new format version here", OnDiskGraphIndex.CURRENT_VERSION, FORMATS[FORMATS.length - 1]);
        for (int version : FORMATS) check("formats 2 to 7 into " + version, parts(0, equal(FORMATS.length)), FORMATS, version, (s, i) -> i % 10 != 3, false);
    }

    /** One format at a time into the current one, as when a store that has always written one is upgraded. */
    @Test
    public void everyFormatIsUpgraded() throws Exception {
        for (int from : FORMATS) check("format " + from + " into the current", parts(0, equal(2)), new int[] {from, from}, OnDiskGraphIndex.CURRENT_VERSION, null, false);
    }

    /** The formats that hold layers and gaps. */
    @Test
    public void layersAndGapsInEveryFormatThatHasThem() throws Exception {
        for (int from = 4; from <= OnDiskGraphIndex.CURRENT_VERSION; from++) {
            for (int to = 4; to <= OnDiskGraphIndex.CURRENT_VERSION; to++) check("format " + from + " into " + to + ", layers, gaps", parts(9, equal(2)), new int[] {from, from}, to, null, true);
        }
    }

    @Test
    public void formatsThatCannotHoldTheOutputAreRefused() throws Exception {
        assertThrows(IllegalArgumentException.class, () -> MergeOutput.to(dir).withFormatVersion(1));
        assertThrows(IllegalArgumentException.class, () -> MergeOutput.to(dir).withFormatVersion(OnDiskGraphIndex.CURRENT_VERSION + 1));
        Path flat = dir.resolve("flat"), layered = dir.resolve("layered"), out = dir.resolve("merged"), work = Files.createDirectory(dir.resolve("work"));
        parts(0, 500).get(0).write(flat, 16, false, OnDiskGraphIndex.CURRENT_VERSION);
        parts(0, 500).get(0).write(layered, 16, true, OnDiskGraphIndex.CURRENT_VERSION);
        try (var open = new OpenGraphs(List.of(flat, layered));
             var merger = GraphMerger.builder(SIMILARITY).source(open.sources.get(0)).source(open.sources.get(1)).workDirectory(work).memoryLimit(1L << 30).build()) {
            for (int version : new int[] {2, 3}) {
                var e = assertThrows(IllegalArgumentException.class, () -> merger.merge(MergeOutput.to(out).withFormatVersion(version)));
                assertTrue(e.getMessage(), e.getMessage().contains("single layer"));
            }
            assertFalse("refused before any work", Files.exists(out));
        }
        Files.delete(flat);
        Files.delete(layered);
        Files.delete(work);
    }

    @Test
    public void outputsOfDifferentFormats() throws Exception {
        check("into every format at once", parts(0, equal(2)), new int[] {2, 6}, FORMATS, Arrays.asList(stretches(2, FORMATS.length)), false);
        assertEquals(1, passes.size());
    }
}
