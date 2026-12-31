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

import org.junit.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Random;
import java.util.stream.IntStream;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public class TestExternalSorter {
    @Test
    public void parallelSortRanksEveryElement() {
        try (var workers = new Workers("sort", 7)) {
            ranksEveryElement(workers);
        }
    }

    private static void ranksEveryElement(Workers workers) {
        for (int n : new int[] {0, 1, 5, 1000, 100_003}) {
            for (long mask : new long[] {0, 7, 0xffffL << 20, Long.MAX_VALUE}) {
                Random r = new Random(n + mask);
                var sort = new ParallelSort(100_003, workers);
                long[] keys = new long[n];
                for (int i = 0; i < n; i++) sort.keys[i] = keys[i] = r.nextLong() & mask;
                int[] byRank = new int[n];
                Arrays.fill(byRank, -1);
                sort.sort(n);
                sort.forEach((rank, index) -> byRank[rank] = index);
                for (int i = 1; i < n; i++) {
                    long a = keys[byRank[i - 1]], b = keys[byRank[i]];
                    assertTrue(a < b || (a == b && byRank[i - 1] < byRank[i]));
                }
                int[] all = byRank.clone();
                Arrays.sort(all);
                assertArrayEquals(IntStream.range(0, n).toArray(), all);
            }
        }
    }

    /**
     * Records of a size that straddles pages, appended by many threads, read back range by range, each in parts. The
     * threads are the common pool's: a sorter that sorted there too would wait for threads that wait for it.
     */
    @Test(timeout = 60_000)
    public void rangesReturnEveryRecordOnceInKeyOrder() throws Exception {
        for (int bytes : new int[] {8, 104, 256}) {
            Path dir = Files.createTempDirectory("sorter");
            int n = 100_000;
            long bound = 1L << 40;
            long[] expected = new long[n];
            try (var workers = new Workers("sort", 5); var disk = new Disk(4); var sorter = new ExternalSorter(dir, "t", bytes, 4L * 9_001 * (bytes + 12), workers, disk, MemoryBudget.unlimited())) {
                IntStream.range(0, 100).parallel().forEach(b -> {
                    Random r = new Random(b);
                    byte[] block = new byte[1000 * bytes];
                    for (int i = 0; i < 1000; i++) {
                        long key = r.nextInt(3) == 0 ? r.nextInt(50) : r.nextLong() & (bound - 1); // some keys repeat a lot
                        expected[b * 1000 + i] = key;
                        ExternalSorter.putLong(block, i * bytes, key);
                        if (bytes > 8) {
                            ExternalSorter.putLong(block, i * bytes + 8, b * 1000L + i);
                            ExternalSorter.putLong(block, (i + 1) * bytes - 8, ~key);
                        }
                    }
                    sorter.append(block, 0, 1000);
                });
                long[] byId = expected.clone();
                assertEquals(n, sorter.finish());
                assertTrue(sorter.runCount() > 5);
                Arrays.sort(expected);
                boolean[] seen = new boolean[n];
                var segments = sorter.new Segments();
                int at = 0;
                long[] cuts = {0, 3, 50, bound / 7, bound / 7, bound / 2, bound};
                for (int c = 0; c + 1 < cuts.length; c++) {
                    long lo = cuts[c], hi = cuts[c + 1];
                    segments.load(lo, hi);
                    int first = at;
                    assertTrue(sorter.estimate(lo, hi) >= segments.count());
                    for (int part = 0; part < 4; part++) {
                        var cursor = segments.cursor(lo + (hi - lo) * part / 4, lo + (hi - lo) * (part + 1) / 4);
                        for (; cursor.hasNext(); cursor.advance()) {
                            assertEquals(expected[at++], cursor.key());
                            assertEquals(cursor.key(), ExternalSorter.getLong(segments.data(), cursor.offset()));
                            if (bytes == 8) continue;
                            int id = (int) ExternalSorter.getLong(segments.data(), cursor.offset() + 8);
                            assertFalse(seen[id]);
                            seen[id] = true;
                            assertEquals(byId[id], cursor.key());
                            assertEquals(~cursor.key(), ExternalSorter.getLong(segments.data(), cursor.offset() + bytes - 8));
                        }
                    }
                    assertEquals(segments.count(), at - first);
                }
                assertEquals(n, at);
            }
            try (var left = Files.list(dir)) {
                assertEquals(0, left.count());
            }
            Files.delete(dir);
        }
    }
}
