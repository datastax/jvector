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
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.DocIdSetIterator;
import io.github.jbellis.jvector.util.ExplicitThreadLocal;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.util.ThreadSafeGrowableBitSet;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.LockSupport;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * What the {@link StreamingIndex} implementations share: the graph and codes of an index with a model, and the cold
 * start of one without. A cold index records the ordinals it is given and searches them exactly; once its first model
 * is due it fixes the model on the physical-core pool, encodes the recorded vectors and inserts them into a new graph
 * in parallel while inserts keep recording and each places one recorded vector, then holds inserts briefly while the
 * last few join and publishes the graph. Subclasses supply the model and its codes: how the first model is fixed
 * ({@link #fixModel}), how one vector is encoded and placed ({@link #place}) and how a query is scored
 * ({@link #scoreFunction}).
 *
 * @param <C> the compressed vectors the graph is built and searched with
 */
abstract class AbstractStreamingIndex<C> implements StreamingIndex {
    /** Recorded vectors still to join the graph when inserts are held to add the rest; see {@link #fixFirstModel}. */
    private static final int CATCH_UP = 256;

    protected final Supplier<RandomAccessVectorValues> vectors;
    protected final RandomAccessVectorValues source;
    protected final VectorSimilarityFunction similarity;
    protected final Function<BuildScoreProvider, GraphIndexBuilder> builders;
    /** The mean of the vectors added, kept as they arrive; see {@link #mean}. */
    protected final VectorMean.Running mean;
    /** Vectors recorded while the index is cold. */
    protected final AtomicLong recorded = new AtomicLong();
    /**
     * Set while a model is being fixed or trained on the physical-core pool: the first model here, later models by a
     * subclass, so only one runs at a time.
     */
    protected final AtomicBoolean modelWork = new AtomicBoolean();

    /** Null until the index has a model; published once, before {@link #cold} is cleared. */
    protected volatile Live<C> live;
    /** A cold index's recorded ordinals, until the index has a model; then null. */
    protected volatile Cold<C> cold;
    /** Held by inserts and deletes while the index is cold; held exclusively while the first model is published. */
    private final ReentrantReadWriteLock firstModel = new ReentrantReadWriteLock();
    /** How long publishing the first model held inserts, in nanoseconds; 0 until then. */
    private volatile long firstModelPauseNanos;

    /** The parts of an index with a model, published together. */
    protected static final class Live<C> {
        final C codes;
        final BuildScoreProvider scores;
        final GraphIndexBuilder builder;
        final ExplicitThreadLocal<GraphSearcher> searchers;

        Live(C codes, BuildScoreProvider scores, GraphIndexBuilder builder) {
            this.codes = codes;
            this.scores = scores;
            this.builder = builder;
            this.searchers = ExplicitThreadLocal.withInitial(() -> new GraphSearcher(builder.getGraph()));
        }
    }

    /** The parts of a cold index. */
    protected static final class Cold<C> {
        /** Ordinals added, including those with no vector, which get the all-zero code. */
        final ThreadSafeGrowableBitSet added = new ThreadSafeGrowableBitSet(1024);
        /** Ordinals deleted while the index is cold. */
        final ThreadSafeGrowableBitSet deleted = new ThreadSafeGrowableBitSet(1024);
        /** What {@link #builder} returns until the first model is published: an empty graph. */
        final GraphIndexBuilder empty;
        /** Set once the first model is fixed, while the recorded vectors join its graph; inserts help. */
        volatile CatchUp<C> catchUp;

        Cold(GraphIndexBuilder empty) {
            this.empty = empty;
        }
    }

    /** The first model's graph while the recorded vectors join it; see {@link #fixFirstModel}. */
    protected static final class CatchUp<C> {
        final Live<C> next;
        /** Recorded ordinals placed in {@link #next}, or claimed by the thread placing them. */
        final ThreadSafeGrowableBitSet placed;
        final AtomicLong bytes = new AtomicLong();
        /** Where inserts look for the next recorded ordinal to place. */
        final AtomicInteger cursor = new AtomicInteger();

        CatchUp(Live<C> next, int capacity) {
            this.next = next;
            this.placed = new ThreadSafeGrowableBitSet(capacity);
        }
    }

    protected AbstractStreamingIndex(RandomAccessVectorValues vectors, VectorSimilarityFunction similarity,
                                     Function<BuildScoreProvider, GraphIndexBuilder> builders) {
        this.source = Objects.requireNonNull(vectors, "vectors");
        this.vectors = vectors.threadLocalSupplier();
        this.similarity = Objects.requireNonNull(similarity, "similarity");
        this.builders = Objects.requireNonNull(builders, "builders");
        this.mean = new VectorMean.Running(vectors.dimension());
    }

    /** Starts the index cold; called by a subclass constructor that has no model. */
    protected final void startCold() {
        cold = new Cold<>(builders.apply(BuildScoreProvider.randomAccessScoreProvider(source, similarity)));
    }

    /** Starts the index with a model; called by a subclass constructor that has one. */
    protected final void startLive(Live<C> l) {
        live = l;
    }

    // ---------------------------------------------------------------------------------------------
    // What subclasses supply

    /**
     * Fixes the first model on the vectors recorded so far and returns the parts that use it, with an empty graph;
     * null if there is nothing to fix it on. Runs on the physical-core pool, while inserts keep recording.
     */
    protected abstract Live<C> fixModel(Cold<C> c);

    /** True once enough has been recorded for the first model. */
    protected abstract boolean isFirstModelDue();

    /** Called with inserts held, just before the first model's graph is published; {@code bytes} is what it added. */
    protected abstract void onFirstModel(Live<C> next, long bytes);

    /** Encodes the vector at {@code ordinal} and inserts it into the graph; returns the memory both added. */
    protected abstract long place(Live<C> l, int ordinal);

    /** The compressed scores of {@code query} against the index's codes. */
    protected abstract ScoreFunction.ApproximateScoreFunction scoreFunction(Live<C> l, VectorFloat<?> query);

    // ---------------------------------------------------------------------------------------------
    // Cold start

    /**
     * COSINE is undefined for a zero vector, so a COSINE index rejects zero vectors and queries, as
     * {@link VectorUtil#l2normalize} does; callers validate vectors before adding or searching them.
     */
    protected final void checkVector(VectorFloat<?> v) {
        if (similarity == VectorSimilarityFunction.COSINE && v != null && !(VectorUtil.dotProduct(v, v) > 0f))
            throw new IllegalArgumentException("COSINE similarity is undefined for a zero vector");
    }

    /** Called for each vector a cold index records, before searches can see it; the vector is valid. */
    protected void onRecord(int ordinal) {
    }

    /** Records {@code ordinal} if the index is still cold and returns null; returns its live parts if it has a model. */
    protected final Live<C> recordIfCold(int ordinal) {
        var lock = firstModel.readLock();
        lock.lock();
        try {
            Live<C> l = live;
            if (l != null) return l;
            VectorFloat<?> v = vectors.get().getVector(ordinal);
            checkVector(v);
            onRecord(ordinal);
            if (v != null) mean.accept(v);
            Cold<C> c = cold;
            c.added.set(ordinal); // last, so a search that finds the ordinal can read its vector
            recorded.incrementAndGet();
            // Once the first model is fixed, each insert places one recorded vector, so the backlog cannot outgrow
            // the catch-up however fast inserts arrive.
            CatchUp<C> u = c.catchUp;
            if (u != null) placeOneRecorded(c, u);
            return null;
        } finally {
            lock.unlock();
        }
    }

    /** Fixes the first model on the physical-core pool once it is due. */
    protected final void afterColdInsert() {
        if (!isFirstModelDue() || !modelWork.compareAndSet(false, true)) return;
        try {
            PhysicalCoreExecutor.pool().execute(() -> {
                try {
                    fixFirstModel();
                } finally {
                    modelWork.set(false);
                }
            });
        } catch (RuntimeException e) {
            modelWork.set(false);
            throw e;
        }
    }

    /**
     * True while the index is cold and its first model has not started catching up. The first model is published by
     * setting {@code live} and then clearing {@code cold}, so a null {@code cold} means {@code live} is set.
     */
    protected final boolean awaitingCatchUp() {
        Cold<C> c = cold;
        return c != null && c.catchUp == null;
    }

    /**
     * Fixes the first model now, on whatever has been recorded, if the index is still cold, waiting for model work in
     * progress first. Call only while no vectors are being added.
     */
    protected final void fixFirstModelNow() {
        while (!modelWork.compareAndSet(false, true)) LockSupport.parkNanos(1_000_000);
        try {
            if (live == null && recorded.get() > 0) fixFirstModel();
        } finally {
            modelWork.set(false);
        }
    }

    /**
     * Fixes the first model, then encodes the recorded vectors with it and inserts them into a new graph in parallel,
     * while inserts keep recording and help. Once few are left, inserts wait while the rest join and the index
     * publishes its graph; until then searches score the recorded vectors exactly.
     */
    private void fixFirstModel() {
        if (live != null) return;
        Cold<C> c = cold;
        Live<C> next = fixModel(c);
        if (next == null) return;
        var u = new CatchUp<>(next, Math.max(1024, c.added.length()));
        c.catchUp = u;
        // Catch up with the recorded vectors while inserts continue and help; each round takes what is left.
        for (int round = 0; round < 8 && insertRecorded(c, u) > CATCH_UP; round++) { }
        var lock = firstModel.writeLock();
        lock.lock();
        long pauseStart = System.nanoTime();
        try {
            if (live != null) return;
            insertRecorded(c, u);
            for (int i = c.deleted.nextSetBit(0); i != DocIdSetIterator.NO_MORE_DOCS;
                 i = i + 1 < c.deleted.length() ? c.deleted.nextSetBit(i + 1) : DocIdSetIterator.NO_MORE_DOCS)
                next.builder.markNodeDeleted(i);
            onFirstModel(next, u.bytes.get());
            live = next;
            cold = null;
            firstModelPauseNanos = System.nanoTime() - pauseStart;
        } finally {
            lock.unlock();
        }
    }

    /**
     * Encodes and inserts, in parallel on the physical-core pool, the recorded ordinals not yet placed.
     *
     * @return how many it found to place
     */
    private int insertRecorded(Cold<C> c, CatchUp<C> u) {
        var added = c.added;
        int upper = added.length();
        int[] todo = java.util.stream.IntStream.range(0, upper).filter(o -> added.get(o) && !u.placed.get(o)).toArray();
        if (todo.length == 0) return 0;
        PhysicalCoreExecutor.pool().submit(() -> java.util.Arrays.stream(todo).parallel().forEach(ordinal -> {
            if (!u.placed.getAndSet(ordinal)) u.bytes.addAndGet(place(u.next, ordinal));
        })).join();
        return todo.length;
    }

    /** Places the next recorded ordinal no one has placed yet, if the insert finds one nearby. */
    private void placeOneRecorded(Cold<C> c, CatchUp<C> u) {
        int from = u.cursor.get();
        for (int tries = 0; tries < 64; tries++) {
            int o = c.added.nextSetBit(from);
            if (o == DocIdSetIterator.NO_MORE_DOCS) return;
            u.cursor.accumulateAndGet(o + 1, Math::max);
            if (!u.placed.getAndSet(o)) {
                u.bytes.addAndGet(place(u.next, o));
                return;
            }
            from = o + 1;
        }
    }

    /**
     * Marks {@code ordinal} deleted: searches no longer return it, and graph cleanup removes it. Its code stays until
     * then, since searches may still pass through it.
     */
    @Override
    public void markDeleted(int ordinal) {
        Live<C> l = live;
        if (l == null) {
            var lock = firstModel.readLock();
            lock.lock();
            try {
                l = live;
                if (l == null) {
                    cold.deleted.set(ordinal);
                    return;
                }
            } finally {
                lock.unlock();
            }
        }
        l.builder.markNodeDeleted(ordinal);
    }

    // ---------------------------------------------------------------------------------------------
    // Searching

    /**
     * The {@code topK} nearest vectors to {@code query}: a graph search with compressed scores for {@code rerankK}
     * candidates, reranked with exact scores from the caller's vectors. While the index is cold, every recorded
     * vector is scored exactly, so the results are exact; callers that search the graph themselves use this until
     * {@link #hasModel}.
     */
    @Override
    public SearchResult search(VectorFloat<?> query, int topK, int rerankK, Bits acceptOrds) {
        checkVector(query);
        Live<C> l = live;
        if (l == null) {
            Cold<C> c = cold;
            if (c != null) return searchRecorded(c, query, topK, acceptOrds);
            l = live; // published before the recorded ordinals are dropped
        }
        return search(l, scoreFunction(l, query), query, topK, rerankK, acceptOrds);
    }

    /** A graph search with {@code score}, reranked with exact scores of {@code query}. */
    protected final SearchResult search(Live<C> l, ScoreFunction.ApproximateScoreFunction score, VectorFloat<?> query,
                                        int topK, int rerankK, Bits acceptOrds) {
        var provider = new DefaultSearchScoreProvider(score, vectors.get().rerankerFor(query, similarity));
        var searcher = l.searchers.get();
        searcher.setView(l.builder.getGraph().getView());
        // No threshold or rerank floor: unclamped dot-product scores can be negative.
        return searcher.search(provider, topK, rerankK, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, acceptOrds);
    }

    /** The {@code topK} best of a cold index's recorded vectors, each scored exactly. */
    private SearchResult searchRecorded(Cold<C> c, VectorFloat<?> query, int topK, Bits acceptOrds) {
        var source = vectors.get();
        var best = new java.util.PriorityQueue<SearchResult.NodeScore>(
                java.util.Comparator.comparingDouble((SearchResult.NodeScore n) -> n.score));
        var added = c.added;
        int scored = 0;
        for (int o = added.nextSetBit(0); o != DocIdSetIterator.NO_MORE_DOCS;
             o = o + 1 < added.length() ? added.nextSetBit(o + 1) : DocIdSetIterator.NO_MORE_DOCS) {
            if (c.deleted.get(o) || !acceptOrds.get(o)) continue;
            VectorFloat<?> v = source.getVector(o);
            if (v == null) continue;
            float score = similarity.compare(query, v);
            scored++;
            if (best.size() < topK) best.add(new SearchResult.NodeScore(o, score));
            else if (score > best.peek().score) {
                best.poll();
                best.add(new SearchResult.NodeScore(o, score));
            }
        }
        var nodes = new SearchResult.NodeScore[best.size()];
        for (int i = nodes.length - 1; i >= 0; i--) nodes[i] = best.poll();
        return new SearchResult(nodes, scored, 0, 0, 0, Float.POSITIVE_INFINITY);
    }

    /**
     * The scores for searching {@link #graph} with a searcher of the caller's own, such as one that resumes searches:
     * compressed scores reranked with exact scores from the caller's vectors. While the index is cold its graph is
     * empty and these are exact scores; search with {@link #search} until {@link #hasModel}.
     */
    @Override
    public SearchScoreProvider searchScoreProviderFor(VectorFloat<?> query) {
        checkVector(query);
        Live<C> l = live;
        if (l == null) {
            if (cold != null) return DefaultSearchScoreProvider.exact(query, similarity, vectors.get());
            l = live; // published before the recorded ordinals are dropped
        }
        return new DefaultSearchScoreProvider(scoreFunction(l, query), vectors.get().rerankerFor(query, similarity));
    }

    // ---------------------------------------------------------------------------------------------
    // Accessors

    /** True once the index has its first model and searches use its graph. */
    @Override
    public boolean hasModel() {
        return live != null;
    }

    /**
     * The mean of every vector added, kept as vectors arrive, so writing the index needs no pass over the vectors
     * to center them (as NVQ does); deleted vectors stay in it. Null before any vector with a value was added.
     */
    @Override
    public VectorFloat<?> mean() {
        return mean.mean();
    }

    public VectorSimilarityFunction similarityFunction() {
        return similarity;
    }

    /** The graph; empty until a cold index has its model. */
    @Override
    public OnHeapGraphIndex graph() {
        return (OnHeapGraphIndex) builder().getGraph();
    }

    /** The graph builder, for finishing the graph (cleanup) or writing it; see {@link #graph}. */
    @Override
    public GraphIndexBuilder builder() {
        Live<C> l = live;
        if (l != null) return l.builder;
        Cold<C> c = cold;
        return c != null ? c.empty : live.builder;
    }

    /** How long publishing a cold index's first model held inserts, in nanoseconds; 0 before then or when warm. */
    public long firstModelPauseNanos() {
        return firstModelPauseNanos;
    }

    /** The heap a cold index holds for its record of ordinals and its empty graph; 0 once it has a model. */
    protected final long coldBytes() {
        Cold<C> c = cold;
        return c == null ? 0 : (c.added.length() + c.deleted.length()) / 8 + c.empty.getGraph().ramBytesUsed();
    }
}
