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

import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.LuceneTestCase;
import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/// Several flushes writing at once, each with its own [OnDiskParallelGraphIndexWriter] but all
/// passing the same executor to [OnDiskParallelGraphIndexWriter.Builder#withExecutor], as a
/// server that flushes several memtables concurrently might.
///
/// Every flush must produce the same bytes as when it writes alone, a failure in one flush must
/// not affect the others, and no writer may shut the shared executor down. The last test shows
/// the one unsafe arrangement: running the flushes themselves on the shared executor.
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestParallelWriterSharedExecutor extends LuceneTestCase {
    private static final int FLUSHES = 6, SIZE = 2000, DIMENSIONS = 24, POOL_THREADS = 4;

    @Test(timeout = 120_000)
    public void concurrentFlushesOnSharedExecutorMatchSoloWrites() throws Exception {
        var graphs = buildGraphs();
        var shared = Executors.newFixedThreadPool(POOL_THREADS);
        var flushers = Executors.newFixedThreadPool(FLUSHES);
        var paths = new ArrayList<Path>();
        try {
            // reference output: each graph written alone on a dedicated pool
            var expected = new ArrayList<byte[]>();
            for (var g : graphs) {
                var path = tempFile(paths);
                write(g, path, null, -1);
                expected.add(Files.readAllBytes(path));
            }

            for (int round = 0; round < 3; round++) {
                var start = new CountDownLatch(1);
                var outputs = new ArrayList<Path>();
                var futures = new ArrayList<Future<?>>();
                for (var g : graphs) {
                    var path = tempFile(paths);
                    outputs.add(path);
                    futures.add(flushers.submit(() -> {
                        start.await();
                        write(g, path, shared, -1);
                        return null;
                    }));
                }
                start.countDown();
                for (var f : futures) f.get(60, TimeUnit.SECONDS);

                for (int i = 0; i < graphs.size(); i++) {
                    assertArrayEquals("round " + round + ", flush " + i + " differs from its solo write",
                            expected.get(i), Files.readAllBytes(outputs.get(i)));
                }
            }
            assertFalse("a writer shut down the caller's executor", shared.isShutdown());
            assertEquals(42, shared.submit(() -> 42).get(10, TimeUnit.SECONDS).intValue());
        } finally {
            shutdown(flushers);
            shutdown(shared);
            for (var p : paths) Files.deleteIfExists(p);
        }
    }

    @Test(timeout = 120_000)
    public void failingFlushDoesNotDisturbOthersOnSharedExecutor() throws Exception {
        var graphs = buildGraphs();
        var shared = Executors.newFixedThreadPool(POOL_THREADS);
        var flushers = Executors.newFixedThreadPool(FLUSHES);
        var paths = new ArrayList<Path>();
        try {
            var expected = new ArrayList<byte[]>();
            for (var g : graphs) {
                var path = tempFile(paths);
                write(g, path, null, -1);
                expected.add(Files.readAllBytes(path));
            }

            var start = new CountDownLatch(1);
            var outputs = new ArrayList<Path>();
            var futures = new ArrayList<Future<?>>();
            for (int i = 0; i < graphs.size(); i++) {
                var g = graphs.get(i);
                var path = tempFile(paths);
                outputs.add(path);
                // flush 0 fails partway through its records
                int failAt = i == 0 ? SIZE / 2 : -1;
                futures.add(flushers.submit(() -> {
                    start.await();
                    write(g, path, shared, failAt);
                    return null;
                }));
            }
            start.countDown();

            var failure = assertThrows(ExecutionException.class, () -> futures.get(0).get(60, TimeUnit.SECONDS));
            assertTrue("unexpected failure " + failure.getCause(), hasCause(failure, "injected flush failure"));
            for (int i = 1; i < graphs.size(); i++) {
                futures.get(i).get(60, TimeUnit.SECONDS);
                assertArrayEquals("flush " + i + " was affected by another flush's failure",
                        expected.get(i), Files.readAllBytes(outputs.get(i)));
            }
            assertFalse(shared.isShutdown());
            assertEquals(42, shared.submit(() -> 42).get(10, TimeUnit.SECONDS).intValue());
        } finally {
            shutdown(flushers);
            shutdown(shared);
            for (var p : paths) Files.deleteIfExists(p);
        }
    }

    /// The unsafe arrangement: the flushes run on the same bounded pool they pass to the writer.
    /// Each flush holds a pool thread while it waits for its record tasks, which are queued
    /// behind it on the same pool. With as many flushes as pool threads, nothing progresses.
    @Test(timeout = 120_000)
    public void flushesRunningOnTheSharedExecutorStarveIt() throws Exception {
        var graphs = buildGraphs().subList(0, 2);
        var shared = Executors.newFixedThreadPool(graphs.size());
        var paths = new ArrayList<Path>();
        try {
            var futures = new ArrayList<Future<?>>();
            for (var g : graphs) {
                var path = tempFile(paths);
                futures.add(shared.submit(() -> {
                    write(g, path, shared, -1);
                    return null;
                }));
            }
            assertThrows("flushes on their own executor completed; expected thread starvation",
                    TimeoutException.class, () -> futures.get(0).get(5, TimeUnit.SECONDS));
        } finally {
            // the queued record tasks never ran; cancel them so the blocked flushes return
            for (var queued : shared.shutdownNow()) {
                if (queued instanceof Future) ((Future<?>) queued).cancel(true);
            }
            shared.awaitTermination(30, TimeUnit.SECONDS);
            for (var p : paths) Files.deleteIfExists(p);
        }
    }

    private static final class Source {
        final RandomAccessVectorValues values;
        final ImmutableGraphIndex graph;

        Source(RandomAccessVectorValues values, ImmutableGraphIndex graph) {
            this.values = values;
            this.graph = graph;
        }
    }

    /// One distinct graph per flush, so a record written into the wrong file would show up.
    private static List<Source> buildGraphs() throws Exception {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var sources = new ArrayList<Source>();
        for (int f = 0; f < FLUSHES; f++) {
            var random = new Random(1000 + f);
            var list = new ArrayList<VectorFloat<?>>();
            for (int n = 0; n < SIZE; n++) {
                var v = vts.createFloatVector(DIMENSIONS);
                for (int d = 0; d < DIMENSIONS; d++) v.set(d, random.nextFloat() - 0.5f);
                list.add(v);
            }
            var values = new ListRandomAccessVectorValues(list, DIMENSIONS);
            var builder = new GraphIndexBuilder(values, VectorSimilarityFunction.EUCLIDEAN,
                    16, 64, 1.2f, 1.2f, true);
            sources.add(new Source(values, TestUtil.buildSequentially(builder, values)));
        }
        return sources;
    }

    /// Writes one graph with inline vectors; {@code failAt >= 0} makes that record's supplier throw.
    private static void write(Source source, Path path, ExecutorService executor, int failAt) throws Exception {
        try (var writer = new OnDiskParallelGraphIndexWriter.Builder(source.graph, path)
                .withParallelWorkerThreads(POOL_THREADS)
                .withExecutor(executor)
                .with(new InlineVectors(DIMENSIONS))
                .build()) {
            writer.write(Feature.singleStateFactory(FeatureId.INLINE_VECTORS, ordinal -> {
                if (ordinal == failAt) throw new IllegalStateException("injected flush failure");
                return new InlineVectors.State(source.values.getVector(ordinal));
            }));
        }
    }

    private static Path tempFile(List<Path> paths) throws Exception {
        var path = Files.createTempFile("parallel-shared-executor", ".idx");
        paths.add(path);
        return path;
    }

    private static boolean hasCause(Throwable t, String message) {
        for (; t != null; t = t.getCause()) {
            if (message.equals(t.getMessage())) return true;
        }
        return false;
    }

    private static void shutdown(ExecutorService executor) throws InterruptedException {
        executor.shutdownNow();
        executor.awaitTermination(30, TimeUnit.SECONDS);
    }
}
