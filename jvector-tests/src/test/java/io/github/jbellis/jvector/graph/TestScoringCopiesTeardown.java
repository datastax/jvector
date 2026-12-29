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

package io.github.jbellis.jvector.graph;

import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.ExceptionUtils;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.Test;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;
import java.util.function.IntConsumer;
import java.util.stream.IntStream;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/**
 * The per-thread copies the library makes of a caller's value-shared vectors for scoring are closed once the library
 * is done with them, and the caller's own vectors and providers stay open (#764, section 1).
 */
public class TestScoringCopiesTeardown {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final int SIZE = 256;
    private static final int DIMENSION = 32;

    /**
     * A value-shared source whose copies count themselves and fail any read after they are closed, so a test sees
     * both a copy left open and one closed too early. The source itself is never closed by the library.
     */
    static final class CountingRavv implements RandomAccessVectorValues, AutoCloseable {
        private final List<VectorFloat<?>> vectors;
        private final AtomicInteger created;
        private final AtomicInteger closed;
        private final AtomicBoolean sourceClosed;
        private final AtomicInteger readsAfterClose;
        private final boolean source;
        /** Runs on each read through a copy or the source, before the vector is returned. */
        private final IntConsumer onRead;
        private volatile boolean isClosed;

        CountingRavv(List<VectorFloat<?>> vectors) {
            this(vectors, node -> {});
        }

        CountingRavv(List<VectorFloat<?>> vectors, IntConsumer onRead) {
            this(vectors, new AtomicInteger(), new AtomicInteger(), new AtomicBoolean(), new AtomicInteger(), true,
                 onRead);
        }

        private CountingRavv(List<VectorFloat<?>> vectors, AtomicInteger created, AtomicInteger closed,
                             AtomicBoolean sourceClosed, AtomicInteger readsAfterClose, boolean source,
                             IntConsumer onRead) {
            this.vectors = vectors;
            this.created = created;
            this.closed = closed;
            this.sourceClosed = sourceClosed;
            this.readsAfterClose = readsAfterClose;
            this.source = source;
            this.onRead = onRead;
        }

        int created() {
            return created.get();
        }

        int open() {
            return created.get() - closed.get();
        }

        @Override
        public int size() {
            return vectors.size();
        }

        @Override
        public int dimension() {
            return vectors.get(0).length();
        }

        @Override
        public VectorFloat<?> getVector(int node) {
            if (isClosed) {
                readsAfterClose.incrementAndGet();
                throw new IllegalStateException("read through a closed copy");
            }
            onRead.accept(node);
            return vectors.get(node);
        }

        @Override
        public boolean isValueShared() {
            return true;
        }

        @Override
        public RandomAccessVectorValues copy() {
            created.incrementAndGet();
            return new CountingRavv(vectors, created, closed, sourceClosed, readsAfterClose, false, onRead);
        }

        @Override
        public void close() {
            if (source) {
                sourceClosed.set(true);
                return;
            }
            if (!isClosed) {
                isClosed = true;
                closed.incrementAndGet();
            }
        }

        void assertAllCopiesClosedAndSourceOpen() {
            assertTrue("no per-thread copies were made", created.get() > 0);
            assertEquals("per-thread copies left open", 0, open());
            assertFalse("the caller's source was closed", sourceClosed.get());
            assertEquals("reads through a closed copy", 0, readsAfterClose.get());
            assertNotNull(getVector(0));
        }
    }

    private static void pause(int millis) {
        try {
            Thread.sleep(millis);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    /** Whether {@code failure} is {@code thrown} or in its cause chain: ForkJoinTask.join may rethrow copies of it. */
    private static void assertCausedBy(Throwable failure, Throwable thrown) {
        Throwable cause = thrown;
        while (cause != null && cause != failure) cause = cause.getCause();
        assertSame(thrown.toString(), failure, cause);
    }

    private static List<VectorFloat<?>> randomVectors(int count, int dimension) {
        var random = new Random(42);
        var vectors = new ArrayList<VectorFloat<?>>(count);
        for (int i = 0; i < count; i++) {
            var v = vts.createFloatVector(dimension);
            for (int d = 0; d < dimension; d++) v.set(d, random.nextFloat() * 2 - 1);
            vectors.add(v);
        }
        return vectors;
    }

    private static GraphIndexBuilder.Builder settings(GraphIndexBuilder.Builder builder, ForkJoinPool pool) {
        return builder.withBeamWidth(32).withNeighborOverflow(1.2f).withAlpha(1.2f)
                .withSimdExecutor(pool).withParallelExecutor(pool);
    }

    @Test
    public void builderClosesTheProviderItMadeFromTheCallersVectors() throws Exception {
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION));
        var pool = new ForkJoinPool(4);
        try {
            var builder = settings(GraphIndexBuilder.builder(ravv, VectorSimilarityFunction.EUCLIDEAN, 8), pool).build();
            // build() ends with cleanup(), which scores through the provider's copies, so they must still be open
            builder.build(ravv);
            assertTrue("the provider's copies were closed before the builder", ravv.open() > 0);
            builder.close();
            ravv.assertAllCopiesClosedAndSourceOpen();
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    @SuppressWarnings("deprecation")
    public void deprecatedConstructorClosesTheProviderItMade() throws Exception {
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION));
        var builder = new GraphIndexBuilder(ravv, VectorSimilarityFunction.EUCLIDEAN, 8, 32, 1.2f, 1.2f, false);
        builder.build(ravv);
        builder.close();
        ravv.assertAllCopiesClosedAndSourceOpen();
    }

    @Test
    public void callersProviderStaysOpenUntilTheCallerClosesIt() throws Exception {
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION));
        var provider = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        var pool = new ForkJoinPool(4);
        try {
            try (var builder = settings(GraphIndexBuilder.builder(provider, DIMENSION, 8), pool).build()) {
                builder.build(ravv);
            }
            assertTrue("the builder closed the caller's provider", ravv.open() > 0);
            // still usable: the caller may score with it after the builder is closed
            provider.searchProviderFor(0).scoreFunction().similarityTo(1);
            provider.close();
            ravv.assertAllCopiesClosedAndSourceOpen();
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    public void providerUsedAfterCloseMakesCopiesALaterCloseReleases() {
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION));
        var provider = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.DOT_PRODUCT);
        float before = provider.searchProviderFor(0).scoreFunction().similarityTo(1);
        provider.close();
        assertEquals(0, ravv.open());
        int createdBefore = ravv.created();
        assertEquals(before, provider.searchProviderFor(0).scoreFunction().similarityTo(1), 0f);
        assertTrue(ravv.created() > createdBefore);
        provider.close();
        ravv.assertAllCopiesClosedAndSourceOpen();
    }

    @Test
    public void byteBuilderClosesTheProviderItMade() throws Exception {
        var created = new AtomicInteger();
        var closed = new AtomicInteger();
        var bytes = new TestThreadLocalCopies.CloseTrackingByteRavv(created, closed, true);
        var pool = new ForkJoinPool(2);
        try {
            var builder = settings(GraphIndexBuilder.builder(bytes, ByteVectorSimilarityFunction.EUCLIDEAN, 8), pool)
                    .build();
            builder.build(bytes);
            assertTrue(created.get() > closed.get());
            builder.close();
            assertTrue(created.get() > 0);
            assertEquals(created.get(), closed.get());
        } finally {
            pool.shutdownNow();
        }
    }

    private static Function<BuildScoreProvider, GraphIndexBuilder> builders(ForkJoinPool pool) {
        return scores -> settings(GraphIndexBuilder.builder(scores, DIMENSION, 8), pool).build();
    }

    private static void addAndSearch(StreamingIndex<VectorFloat<?>> index, CountingRavv ravv) {
        for (int i = 0; i < ravv.size(); i++) index.add(i);
        index.prepareForFlush();
        var result = index.search(ravv.getVector(3), 5, 10, Bits.ALL);
        assertEquals(5, result.getNodes().length);
    }

    @Test
    public void streamingExactIndexReleasesItsCopiesWithItsBuilder() throws Exception {
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION));
        var pool = new ForkJoinPool(4);
        try {
            var index = StreamingExactIndex.forFloats(ravv, VectorSimilarityFunction.EUCLIDEAN, builders(pool));
            addAndSearch(index, ravv);
            index.close();
            // the caller may still finish the graph after closing the index
            index.builder().cleanup();
            assertTrue(ravv.open() > 0);
            index.builder().close();
            ravv.assertAllCopiesClosedAndSourceOpen();
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    public void streamingPQIndexReleasesItsCopiesWithItsBuilder() throws Exception {
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION));
        var options = new StreamingPQIndex.Options();
        options.trainingCount = 64;
        options.finishModelAtFlush = true;
        var pool = new ForkJoinPool(4);
        try {
            var index = StreamingPQIndex.coldStart(ravv, VectorSimilarityFunction.EUCLIDEAN, 8, 16, builders(pool),
                                                   options);
            addAndSearch(index, ravv);
            assertTrue("the index never trained", index.hasModel());
            index.close();
            index.builder().close();
            ravv.assertAllCopiesClosedAndSourceOpen();
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    public void ashTrainingAndEncodingCloseTheirCopies() throws IOException {
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION));
        var ash = AsymmetricHashing.initialize(ravv, VectorSimilarityFunction.DOT_PRODUCT, AsymmetricHashing.ITQ,
                                               AsymmetricHashing.HEADER_BITS + 16, 1, 1);
        ravv.assertAllCopiesClosedAndSourceOpen();
        int afterTraining = ravv.created();
        var pool = new ForkJoinPool(4);
        try {
            assertEquals(SIZE, ash.encodeAll(ravv, pool).count());
        } finally {
            pool.shutdownNow();
        }
        assertTrue("encoding made no copies", ravv.created() > afterTraining);
        ravv.assertAllCopiesClosedAndSourceOpen();
    }

    @Test
    public void vectorAccessScansCloseTheirCopies() {
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION));
        var pool = new ForkJoinPool(4);
        try {
            int[] ordinals = IntStream.range(0, SIZE).map(i -> SIZE - 1 - i).toArray();
            var selected = VectorAccess.copySelected(ravv, ordinals, pool);
            assertEquals(SIZE, selected.size());
            var seen = new int[SIZE];
            VectorAccess.forEach(ravv, SIZE, i -> SIZE - 1 - i, pool, (position, vector) -> seen[position] = 1);
            assertEquals(SIZE, IntStream.of(seen).sum());
            ravv.assertAllCopiesClosedAndSourceOpen();
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    public void failedVectorAccessScanKeepsItsFailureAndClosesCopiesAfterItsWorkers() {
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION));
        var failure = new IllegalStateException("simulated consumer failure");
        var calls = new AtomicInteger();
        var pool = new ForkJoinPool(4);
        try {
            // fail partway through rather than on a fixed position, whose range may run last, so siblings are still
            // reading when the failure returns
            var thrown = assertThrows(IllegalStateException.class, () ->
                    VectorAccess.forEach(ravv, SIZE, i -> i, pool, (position, vector) -> {
                        if (calls.incrementAndGet() == 20) throw failure;
                        pause(2);
                    }));
            assertCausedBy(failure, thrown);
            assertTrue(pool.awaitQuiescence(30, TimeUnit.SECONDS));
            ravv.assertAllCopiesClosedAndSourceOpen();
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    public void buildingTwiceSharesTheProviderUntilTheLastBuilderCloses() throws Exception {
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION));
        var pool = new ForkJoinPool(4);
        try {
            var settings = settings(GraphIndexBuilder.builder(ravv, VectorSimilarityFunction.EUCLIDEAN, 8), pool);
            var first = settings.build();
            var second = settings.build();
            first.build(ravv);
            second.build(ravv);
            first.close();
            first.close(); // closing a builder again must not release the other builder's lease
            assertTrue("closing one builder closed the copies the other uses", ravv.open() > 0);
            second.cleanup();
            second.close();
            ravv.assertAllCopiesClosedAndSourceOpen();
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    public void builderClosesItsCopiesWhenReleasingCachesFails() {
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION));
        var exact = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        var failure = new IllegalStateException("simulated cache release failure");
        var failing = new AtomicBoolean(); // build() releases the caches too, at the end of its cleanup
        var provider = new BuildScoreProvider() {
            public boolean isExact() { return true; }
            public VectorFloat<?> approximateCentroid() { return exact.approximateCentroid(); }
            public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) { return exact.searchProviderFor(vector); }
            public SearchScoreProvider searchProviderFor(int node) { return exact.searchProviderFor(node); }
            public SearchScoreProvider diversityProviderFor(int node) { return exact.diversityProviderFor(node); }
            public void releaseBuildCaches() { if (failing.get()) throw failure; }
        };
        var pool = new ForkJoinPool(4);
        try {
            var builder = settings(GraphIndexBuilder.builder(provider, DIMENSION, 8), pool).build();
            builder.closeWith(exact); // as for a provider the builder made
            builder.build(ravv);
            failing.set(true);
            assertSame(failure, assertThrows(IllegalStateException.class, builder::close));
            ravv.assertAllCopiesClosedAndSourceOpen();
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    public void closingAStreamingBuilderStopsBackgroundWorkBeforeClosingCopies() throws Exception {
        // slow the background training and encoding, not the inserts on this thread, so the background work is still
        // under way when the builder is closed
        var caller = Thread.currentThread();
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION), node -> {
            if (Thread.currentThread() != caller) pause(1);
        });
        var options = new StreamingPQIndex.Options();
        options.trainingCount = 64;
        var pool = new ForkJoinPool(4);
        try {
            var index = StreamingPQIndex.coldStart(ravv, VectorSimilarityFunction.EUCLIDEAN, 8, 16, builders(pool),
                                                   options);
            for (int i = 0; i < ravv.size(); i++) index.add(i);
            // the caller closes the builder without closing the index first
            index.builder().close();
            ravv.assertAllCopiesClosedAndSourceOpen();
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    public void failedAffineInt8EncodingClosesCopiesAfterItsWorkers() {
        var failure = new IllegalStateException("simulated read failure");
        var reads = new AtomicInteger();
        // fail partway through rather than on a fixed node, whose range may run last, so siblings are still reading
        var ravv = new CountingRavv(randomVectors(SIZE, DIMENSION), node -> {
            if (reads.incrementAndGet() == 20) throw failure;
            pause(2);
        });
        var aint8 = new AffineInt8Quantization(DIMENSION, VectorSimilarityFunction.EUCLIDEAN,
                                               vts.createFloatVector(DIMENSION));
        var pool = new ForkJoinPool(4);
        try {
            assertCausedBy(failure, assertThrows(IllegalStateException.class, () -> aint8.encodeAll(ravv, pool)));
            // a sibling still running would make a copy after the close; wait for any, then count
            assertTrue(pool.awaitQuiescence(30, TimeUnit.SECONDS));
            assertEquals("per-thread copies left open", 0, ravv.open());
            assertEquals("reads through a closed copy", 0, ravv.readsAfterClose.get());
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    public void closeAllKeepsThePrimaryFailure() {
        var primary = new IllegalStateException("operation failed");
        var first = new IllegalArgumentException("first close");
        var closedLast = new AtomicBoolean();
        AutoCloseable failing = () -> { throw first; };
        AutoCloseable last = () -> closedLast.set(true);
        ExceptionUtils.closeAll(primary, failing, "not closeable", null, last);
        assertTrue("a close after a failed one was skipped", closedLast.get());
        assertArrayEquals(new Throwable[] {first}, primary.getSuppressed());
    }

    @Test
    public void closeAllThrowsTheFirstFailureAndPrefersAnError() {
        var exception = new IOException("checked");
        var error = new AssertionError("error");
        AutoCloseable checked = () -> { throw exception; };
        AutoCloseable erroring = () -> { throw error; };
        var thrown = assertThrows(RuntimeException.class, () -> ExceptionUtils.closeAll(null, checked));
        assertSame(exception, thrown.getCause());
        assertSame(error, assertThrows(AssertionError.class, () -> ExceptionUtils.closeAll(null, checked, erroring)));
        assertArrayEquals(new Throwable[] {exception}, error.getSuppressed());
    }
}
