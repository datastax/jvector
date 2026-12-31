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
import java.util.Collections;
import java.util.List;
import java.util.function.IntBinaryOperator;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/** Several outputs of one merge. */
public class TestManyOutputs extends MergeChecks {
    @Test
    public void anyNumberOfOutputs() throws Exception {
        for (int sources : new int[] {1, 2, 4, 8}) {
            for (int outputs : new int[] {2, 4, 8}) checkAll(sources + " to " + outputs, parts(0, equal(sources)), stretches(sources, outputs));
        }
    }

    @Test
    public void scatteredOutputs() throws Exception {
        checkAll("2 to 4, scattered", parts(0, equal(2)), (s, i) -> i % 4 == 0, (s, i) -> i % 4 == 1, (s, i) -> i % 4 == 2, (s, i) -> i % 4 == 3);
        checkAll("3 to 2, gaps, 1 in 5 left out", parts(9, equal(3)), (s, i) -> i % 5 != 0 && i % 2 == 0, (s, i) -> i % 5 != 0 && i % 2 == 1);
    }

    @Test
    public void outputsOfVeryDifferentSizes() throws Exception {
        checkAll("a large and a small one", parts(0, equal(2)), (s, i) -> i >= 300, (s, i) -> i < 300);
        checkAll("one of a node, one of a source, and the rest", parts(0, equal(3)), (s, i) -> s == 1 && i == 77, (s, i) -> s == 2, (s, i) -> s != 2 && (s != 1 || i != 77));
    }

    /** As when rows that share a vector go to different outputs. */
    @Test
    public void nodesThatGoIntoSeveralOutputs() throws Exception {
        checkAll("1 in 10 into both", parts(0, equal(2)), (s, i) -> i < 1500 || i % 10 == 0, (s, i) -> i >= 1500 || i % 10 == 0);
        checkAll("everything into three", parts(0, equal(2)), (s, i) -> true, (s, i) -> true, (s, i) -> true);
        checkAll("1 in 3 into two of three, gaps", parts(9, equal(3)), (s, i) -> i % 3 != 0, (s, i) -> i % 3 != 1, (s, i) -> i % 9 == 2);
    }

    /** Too many copies of the nodes for the memory of one pass: more passes, and the same graphs. */
    @Test
    public void outputsThatDoNotFitTogether() throws Exception {
        var everything = new Keep[12];
        Arrays.fill(everything, (Keep) (s, i) -> true);
        int[] current = new int[everything.length];
        Arrays.fill(current, OnDiskGraphIndex.CURRENT_VERSION);
        onePass = false;
        check("everything into twelve", parts(0, equal(2)), new int[] {7, 7}, current, List.of(everything), false);
        assertTrue(passes.toString(), passes.size() > 1);
        assertEquals(12L * N, passes.stream().mapToLong(n -> n).sum());
    }

    /** A selection with ordinals of the test's choosing. */
    private static Keep chosen(Keep keep, IntBinaryOperator ordinals) {
        return new Keep() {
            @Override public boolean keeps(int source, int ordinal) { return keep.keeps(source, ordinal); }
            @Override public int ordinal(int source, int ordinal) { return ordinals.applyAsInt(source, ordinal); }
        };
    }

    @Test
    public void chosenOrdinals() throws Exception {
        int half = N / 2;
        checkAll("the sources in turn", parts(0, equal(2)), chosen((s, i) -> true, (s, i) -> 2 * i + s));
        checkAll("shuffled", parts(0, equal(2)), chosen((s, i) -> true, (s, i) -> (int) ((s * half + i) * 1667L % N)));
        checkAll("reversed, with gaps", parts(0, equal(2)), chosen((s, i) -> i % 5 != 0, (s, i) -> N + 7 - (s * half + i)));
        checkAll("one of two, and gaps in the sources", parts(9, equal(2)), chosen((s, i) -> i % 2 == 0, (s, i) -> 3 * i + s), (s, i) -> i % 2 == 1);
        int[] versions = {4, 5}, outVersions = {4, 5, 6};
        check("in every format with gaps", parts(0, equal(2)), versions, outVersions, java.util.Collections.nCopies(3, chosen((s, i) -> i % 3 == 0, (s, i) -> 2 * i + s)), true);
    }

    @Test
    public void ordinalsThatCannotBeAreRefused() throws Exception {
        List<Path> paths = List.of(dir.resolve("a"), dir.resolve("b"));
        Path out = dir.resolve("merged"), work = Files.createDirectory(dir.resolve("work"));
        for (int s = 0; s < 2; s++) parts(0, 500, 500).get(s).write(paths.get(s), 16, false, OnDiskGraphIndex.CURRENT_VERSION);
        try (var open = new OpenGraphs(paths);
             var merger = GraphMerger.builder(SIMILARITY).source(open.sources.get(0)).source(open.sources.get(1)).workDirectory(work).memoryLimit(1L << 30).build()) {
            var first = MergeOutput.to(out).withOrdinals(0, i -> i);
            refused(merger, "not for source 1", first);
            refused(merger, "for two nodes", first.withOrdinals(1, i -> 499 + i));
            refused(merger, "ordinal -", first.withOrdinals(1, i -> -1 - i));
            refused(merger, "no gaps", first.withOrdinals(1, i -> 501 + i).withFormatVersion(3));
            assertFalse(Files.exists(out));
        }
        for (Path p : paths) Files.delete(p);
        Files.delete(work);
    }

    private static void refused(GraphMerger merger, String why, MergeOutput output) {
        var e = assertThrows(IllegalArgumentException.class, () -> merger.merge(output));
        assertTrue(e.getMessage(), e.getMessage().contains(why));
    }
}
