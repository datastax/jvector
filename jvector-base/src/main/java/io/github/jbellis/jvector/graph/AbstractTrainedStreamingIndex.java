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
import io.github.jbellis.jvector.quantization.MutableCompressedVectors;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.ExceptionUtils;
import io.github.jbellis.jvector.util.OrdinalReservoir;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.util.ThreadSafeGrowableBitSet;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * The lifecycle of a {@link StreamingIndex} whose codes need a trained model, over the caller's float vectors.
 *
 * <p><b>Cold phase.</b> An index created without a model is a graph over the caller's vectors, built and searched
 * with exact scores read from them, while it keeps a {@link OrdinalReservoir uniform sample} of the ordinals added.
 * Once the training count has been added, the model is trained once on that sample in the background, one index at a
 * time across the JVM on a single training thread that spreads the work over the library's physical-core pool; an
 * index waiting its turn holds no thread, and inserts never wait for it.
 * Every node already in the graph is then encoded on the pool, while each insert
 * encodes its own vector. Publishing waits for the inserts in flight, encodes any node still without a code, and
 * makes the codes visible with one volatile write: from then on inserts encode their vector before linking it and
 * graph construction and searches score with the codes, searches reranked with exact scores. The graph is never
 * rebuilt, and an insert or search that began with exact scores finishes with them.</p>
 *
 * <p><b>A failed training</b> is logged and reported by {@link #trainingFailure}. The index keeps scoring exactly and
 * trains again once more vectors have been added, as often as it takes: one training count after the first failure,
 * doubling after each further failure up to {@value #MAX_RETRY_WAIT} training counts.</p>
 *
 * <p><b>The model is fixed</b> for the life of the index. An index created with a model starts with its codes.
 * A caller hands the trained model ({@code model()}) to its next index.</p>
 *
 * <p><b>Flush.</b> {@link #prepareForFlush} drops a training still waiting its turn and waits for a training or
 * encoding under way, but never starts one, unless
 * the index was created to finish its model at flush: then an index that never reached its training count trains on
 * the vectors it has and switches to codes there, which needs no inserts to run.</p>
 *
 * @param <C> the codes the model encodes vectors into
 */
abstract class AbstractTrainedStreamingIndex<C extends MutableCompressedVectors<VectorFloat<?>>>
        extends AbstractStreamingIndex<VectorFloat<?>> {
    private static final Logger logger = LoggerFactory.getLogger(AbstractTrainedStreamingIndex.class);
    /** Trainings run one at a time across the JVM's indexes, as each uses the whole physical-core pool. */
    private static final ReentrantLock TRAINING = new ReentrantLock();
    /**
     * Runs background trainings one at a time, so a training waiting its turn holds no pool worker that graph
     * construction or other trainings need; its one thread exits when idle.
     */
    private static final ThreadPoolExecutor TRAINER = trainer();
    /** The most vectors, in training counts, added between a failed training and the next. */
    private static final int MAX_RETRY_WAIT = 8;

    protected final RandomAccessVectorValues source;
    protected final Supplier<RandomAccessVectorValues> vectors;
    protected final VectorSimilarityFunction similarity;
    private final Scores<C> scores;
    /** The mean of the vectors added, kept as they arrive; see {@link #mean}. */
    private final VectorMean.Running mean;
    /** For a COSINE index whose model centers unit-length vectors: their running mean; else null. */
    private final VectorMean.Running unitMean;
    /** The sample the model is trained on; null for an index created with its model. */
    private final OrdinalReservoir reservoir;
    private final long trainingCount;
    private final boolean finishModelAtFlush;

    /** Held by inserts while the index scores exactly; held exclusively while the codes are published. */
    private final ReentrantReadWriteLock publishing = new ReentrantReadWriteLock();
    /** The codes being filled once the model is trained, until they are published; else null. */
    private volatile Encoding<C> encoding;
    /** Guards starting and closing background work, and {@link #task}. */
    private final Object background = new Object();
    private FutureTask<Void> task;
    private volatile boolean trainingStarted;
    /**
     * The vectors added before training starts: the training count, then more after each failure (see the class
     * comment). Written before {@link #trainingStarted} is cleared and read after it, so inserts see it.
     */
    private long trainAt;
    /** The vectors to add after the next failure before training again; used only by the training task. */
    private long retryWait;
    private volatile Throwable trainingFailure;
    private volatile boolean training;
    private volatile boolean closed;
    /** How long publishing the codes held inserts, in nanoseconds; 0 until then. */
    private volatile long publishPauseNanos;

    // Memory allocated outside inserts (the sample, the model, and the codes of the vectors added while the index
    // scored exactly) is reported on the insert path, heap through add() and native through takeNativeBytes().
    // Guarded by itself; the charge is recounted when the codes are published and on the inserts recountDue picks,
    // which catches memory a model allocates when first used.
    private final Object charges = new Object();
    private final long shallowBytes;
    private long reportedHeap;
    private long reportedNative;
    private long codedOutsideInserts;
    private volatile boolean chargesDue = true;
    private final AtomicLong pendingNative = new AtomicLong();

    /** Codes and their graph scores, published together. */
    protected static final class Live<C> {
        final C codes;
        final BuildScoreProvider scores;
        /** The heap one vector's code takes. */
        final long bytesPerCode;

        protected Live(C codes, BuildScoreProvider scores, long bytesPerCode) {
            this.codes = codes;
            this.scores = scores;
            this.bytesPerCode = bytesPerCode;
        }
    }

    /**
     * Codes being filled after training, with the scores they are published with: which graph nodes have one is
     * claimed in {@link #encoded}.
     */
    private static final class Encoding<C> {
        final Live<C> live;
        final C codes;
        final ThreadSafeGrowableBitSet encoded;

        Encoding(Live<C> live, int capacity) {
            this.live = live;
            this.codes = live.codes;
            this.encoded = new ThreadSafeGrowableBitSet(capacity);
        }
    }

    /**
     * The graph builder's scores: exact until the codes are published, then the codes'. Each call picks once and
     * returns the chosen provider's own score functions, so per-node scoring is unchanged by the switch.
     */
    private static final class Scores<C> implements BuildScoreProvider {
        /** The index's similarity, which exact scores and the codes' scores both estimate. */
        final VectorSimilarityFunction similarity;
        /** Exact scores from the caller's vectors; null for an index created with its model. */
        final BuildScoreProvider exact;
        /** Null until the codes are published; written once. */
        volatile Live<C> live;

        Scores(VectorSimilarityFunction similarity, BuildScoreProvider exact, Live<C> live) {
            this.similarity = similarity;
            this.exact = exact;
            this.live = live;
        }

        private BuildScoreProvider current() {
            Live<C> l = live;
            return l == null ? exact : l.scores;
        }

        @Override
        public boolean isExact() {
            return live == null;
        }

        @Override
        public VectorSimilarityFunction similarityFunction() {
            return similarity;
        }

        @Override
        public VectorFloat<?> approximateCentroid() {
            return current().approximateCentroid();
        }

        @Override
        public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
            return current().searchProviderFor(vector);
        }

        @Override
        public SearchScoreProvider searchProviderFor(ByteSequence<?> vector) {
            return current().searchProviderFor(vector);
        }

        @Override
        public SearchScoreProvider searchProviderFor(int node) {
            return current().searchProviderFor(node);
        }

        @Override
        public SearchScoreProvider diversityProviderFor(int node) {
            return current().diversityProviderFor(node);
        }

        @Override
        public ScoreFunction diversityScoreFunctionFor(int node) {
            return current().diversityScoreFunctionFor(node);
        }

        @Override
        public void beginDiversityPrune() {
            current().beginDiversityPrune();
        }

        @Override
        public void releaseBuildCaches() {
            if (exact != null) exact.releaseBuildCaches();
            Live<C> l = live;
            if (l != null) l.scores.releaseBuildCaches();
        }

        @Override
        public void close() {
            Live<C> l = live;
            ExceptionUtils.closeAll(null, exact, l == null ? null : l.scores);
        }
    }

    /**
     * @param model         the codes of the model the index starts with, or null to start cold
     * @param trainingCount vectors a cold index takes before it trains its model
     */
    protected AbstractTrainedStreamingIndex(RandomAccessVectorValues vectors, VectorSimilarityFunction similarity,
                                            Function<BuildScoreProvider, GraphIndexBuilder> builders, Live<C> model,
                                            long trainingCount, boolean finishModelAtFlush) {
        this(vectors, similarity, builders, model, trainingCount, finishModelAtFlush, false);
    }

    /**
     * @param unitMean whether a COSINE index also keeps the running mean of its vectors scaled to unit length, for a
     *                 model that centers them (see {@link #modelMean})
     */
    protected AbstractTrainedStreamingIndex(RandomAccessVectorValues vectors, VectorSimilarityFunction similarity,
                                            Function<BuildScoreProvider, GraphIndexBuilder> builders, Live<C> model,
                                            long trainingCount, boolean finishModelAtFlush, boolean unitMean) {
        this(vectors, similarity, Objects.requireNonNull(builders, "builders"),
                model != null ? new Scores<>(similarity, null, model)
                        : new Scores<>(similarity, BuildScoreProvider.randomAccessScoreProvider(
                                Objects.requireNonNull(vectors, "vectors"),
                                Objects.requireNonNull(similarity, "similarity")), null),
                trainingCount, finishModelAtFlush, unitMean);
    }

    private AbstractTrainedStreamingIndex(RandomAccessVectorValues vectors, VectorSimilarityFunction similarity,
                                          Function<BuildScoreProvider, GraphIndexBuilder> builders, Scores<C> scores,
                                          long trainingCount, boolean finishModelAtFlush, boolean unitMean) {
        // An index with its model builds with the codes' scores directly; a cold one through the switch.
        super(builders.apply(scores.live != null ? scores.live.scores : scores));
        this.source = Objects.requireNonNull(vectors, "vectors");
        this.vectors = vectors.threadLocalSupplier();
        // The scores' and the index's copies of the caller's vectors serve the graph, and searches over it, until
        // the caller closes the builder. Background training and encoding read them too, so stop it first.
        builder.closeWith((AutoCloseable) this::close);
        builder.closeWith(scores);
        builder.closeWith(this.vectors);
        this.similarity = Objects.requireNonNull(similarity, "similarity");
        this.scores = scores;
        this.mean = new VectorMean.Running(vectors.dimension());
        this.unitMean = unitMean && similarity == VectorSimilarityFunction.COSINE
                ? new VectorMean.Running(vectors.dimension()) : null;
        if (scores.live == null && trainingCount < 1)
            throw new IllegalArgumentException("trainingCount must be positive");
        this.trainingCount = trainingCount;
        this.trainAt = trainingCount;
        this.retryWait = trainingCount;
        this.finishModelAtFlush = finishModelAtFlush;
        this.reservoir = scores.live == null
                ? new OrdinalReservoir((int) Math.min(Integer.MAX_VALUE, trainingCount)) : null;
        this.shallowBytes = RamUsageEstimator.shallowSizeOfInstance(getClass());
    }

    // ---------------------------------------------------------------------------------------------
    // What subclasses supply

    /**
     * Trains the model on {@code sample} and returns empty codes for it, or null if the sample cannot train one.
     * Runs on the training thread, or the caller's thread at a flush, one training at a time across the JVM.
     *
     * @param atFlush true when called by {@link #prepareForFlush}, on whatever the index has
     */
    protected abstract C train(RandomAccessVectorValues sample, boolean atFlush);

    /** The codes' graph scores and per-vector size. */
    protected abstract Live<C> live(C codes);

    /** Heap the index keeps besides its graph, sample and codes, such as the model it started from; none by default. */
    protected long retainedHeapBytes() {
        return 0;
    }

    /** The heap the model of {@code codes} takes, which the codes of vectors do not include. */
    protected abstract long modelHeapBytes(C codes);

    /** The native memory the model of {@code codes} takes. */
    protected abstract long nativeBytesUsed(C codes);

    // ---------------------------------------------------------------------------------------------
    // Adding

    /**
     * Adds the caller's vector at {@code ordinal}; see the class comment.
     *
     * @return the heap the insert added to the index: its graph node, and its code once the index has codes. Memory
     *         allocated outside inserts (the sample, the model, the codes of vectors added before the switch) is
     *         reported by later calls.
     */
    @Override
    public long add(int ordinal) {
        Live<C> l = scores.live;
        long bytes = l != null ? insert(l, ordinal) : addCold(ordinal);
        return bytes + chargeOutsideInserts(ordinal);
    }

    /** Encodes the vector, then links it into the graph with the codes' scores. */
    private long insert(Live<C> l, int ordinal) {
        l.codes.encodeAndSet(ordinal, read(ordinal));
        return builder.addGraphNode(ordinal, l.scores.searchProviderFor(ordinal)) + l.bytesPerCode;
    }

    /** An insert while the index scores exactly, holding off the publication of the codes until it is linked. */
    private long addCold(int ordinal) {
        Live<C> l;
        long bytes = 0;
        var lock = publishing.readLock();
        lock.lock();
        try {
            // The codes may have been published while this insert waited for the lock: then it takes their path.
            l = scores.live;
            if (l == null) bytes = insertCold(ordinal);
        } finally {
            lock.unlock();
        }
        if (l != null) return insert(l, ordinal);
        if (!trainingStarted && reservoir.offered() >= trainAt) startTraining();
        return bytes;
    }

    /** Links the vector with exact scores; once the model is trained, also encodes it. Holds the read lock. */
    private long insertCold(int ordinal) {
        VectorFloat<?> v = read(ordinal);
        reservoir.offer(ordinal);
        Encoding<C> e = encoding;
        if (e != null && !e.encoded.getAndSet(ordinal)) e.codes.encodeAndSet(ordinal, v);
        return builder.addGraphNode(ordinal, scores.exact.searchProviderFor(ordinal));
    }

    /** The caller's vector at {@code ordinal}, checked and added to the mean. */
    private VectorFloat<?> read(int ordinal) {
        VectorFloat<?> v = vectors.get().getVector(ordinal);
        if (v == null) throw new IllegalArgumentException("No vector at ordinal " + ordinal);
        checkVector(v);
        mean.accept(v);
        if (unitMean != null) unitMean.accept(v, (float) (1 / Math.sqrt(VectorUtil.dotProduct(v, v))));
        return v;
    }

    /**
     * COSINE is undefined for a zero vector, so a COSINE index rejects zero vectors and queries, as
     * {@link VectorUtil#l2normalize} does; callers validate vectors before adding or searching them.
     */
    private void checkVector(VectorFloat<?> v) {
        if (similarity == VectorSimilarityFunction.COSINE && !(VectorUtil.dotProduct(v, v) > 0f))
            throw new IllegalArgumentException("COSINE similarity is undefined for a zero vector");
    }

    // ---------------------------------------------------------------------------------------------
    // Training, encoding and publishing

    /** Queues training the model, unless a training has started or a failed one is still ending. */
    private void startTraining() {
        synchronized (background) {
            if (trainingStarted || training || closed) return;
            training = true;
            try {
                task = new FutureTask<>(this::trainAndPublish, null);
                TRAINER.execute(task);
            } catch (RuntimeException e) {
                training = false;
                throw e;
            }
            trainingStarted = true;
        }
    }

    /** Trains the model, encodes every node in the graph while inserts continue, then publishes the codes. */
    private void trainAndPublish() {
        try {
            C codes = trainOnSample(false);
            if (codes == null) return;
            var e = new Encoding<>(live(codes), Math.max(1024, builder.getGraph().getIdUpperBound()));
            encoding = e; // from here each cold insert also encodes its own vector
            encodeGraph(e, true);
            publish(e);
        } catch (Throwable t) {
            encoding = null;
            trainingFailure = t;
            synchronized (background) {
                trainAt = reservoir.offered() + retryWait;
                retryWait = Math.min(2 * retryWait, MAX_RETRY_WAIT * trainingCount);
                trainingStarted = false; // a cold insert retries once trainAt vectors have been added
            }
            logger.warn("Training the streaming index's model failed; the index scores exactly until it retries", t);
        } finally {
            training = false;
        }
    }

    /** The model trained on the sample, as codes; null when there is nothing to train on or the index closed. */
    private C trainOnSample(boolean atFlush) {
        int[] sample = reservoir.sample();
        if (sample.length == 0 || closed) return null;
        TRAINING.lock();
        try {
            return closed ? null : train(new RemappedRandomAccessVectorValues(source, sample), atFlush);
        } finally {
            TRAINING.unlock();
        }
    }

    /**
     * Encodes every node in the graph that has no code yet, in parallel on the pool or on this thread. Walks the
     * graph's nodes, which are the inserted ordinals in whatever order they arrived; stops early once the index
     * is closed.
     */
    private void encodeGraph(Encoding<C> e, boolean parallel) {
        int[] nodes = ((OnHeapGraphIndex) builder.getGraph()).nodeStream(0).toArray();
        if (parallel) {
            PhysicalCoreExecutor.pool().submit(() -> Arrays.stream(nodes).parallel().forEach(n -> encode(e, n))).join();
        } else {
            for (int n : nodes) encode(e, n);
        }
    }

    /** Encodes {@code node} unless another thread has. */
    private void encode(Encoding<C> e, int node) {
        if (closed || e.encoded.getAndSet(node)) return;
        e.codes.encodeAndSet(node, vectors.get().getVector(node));
    }

    /**
     * Publishes the codes: waits for the inserts in flight, encodes any node still without a code, and switches
     * scoring to the codes with one volatile write. Inserts arriving meanwhile wait and then take the codes' path.
     */
    private void publish(Encoding<C> e) {
        var lock = publishing.writeLock();
        lock.lock();
        long start = System.nanoTime();
        try {
            if (closed) return;
            encodeGraph(e, false);
            Live<C> l = e.live;
            synchronized (charges) {
                codedOutsideInserts = (long) builder.getGraph().size(0) * l.bytesPerCode;
            }
            scores.live = l;
            encoding = null;
            trainingFailure = null;
            chargesDue = true;
        } finally {
            publishPauseNanos = System.nanoTime() - start;
            lock.unlock();
        }
    }

    /**
     * Readies the index to be written: drops a training still waiting its turn and waits for a training or encoding
     * under way, so the index has one model or none. It starts no training in the background; an index that finishes
     * its model at flush and has no codes trains on the vectors it has, encodes every vector and switches to the
     * codes, while running searches finish with exact scores. Call only while no vectors are being added.
     */
    @Override
    public void prepareForFlush() {
        awaitBackground();
        if (scores.live != null || !finishModelAtFlush) return;
        synchronized (background) {
            if (closed) return;
            trainingStarted = true; // no background training from here
        }
        C codes = trainOnSample(true);
        if (codes == null) return;
        var e = new Encoding<>(live(codes), Math.max(1024, builder.getGraph().getIdUpperBound()));
        encodeGraph(e, true);
        publish(e);
    }

    /**
     * Stops background training and encoding and waits for them: a training waiting its turn is dropped, an encoding
     * stops at its next vector, and a training under way, which cannot be interrupted, finishes but is not used.
     * Afterwards the index no longer reads the caller's vectors except for the caller's own calls. Call once no vectors
     * are being added.
     */
    @Override
    public void close() {
        synchronized (background) {
            closed = true;
        }
        awaitBackground();
    }

    /** Drops a training still waiting its turn, so no flush or close waits on other indexes, else waits for it. */
    private void awaitBackground() {
        FutureTask<Void> t;
        synchronized (background) {
            t = task;
            if (t != null && TRAINER.remove(t)) {
                task = null;
                training = false;
                trainingStarted = false;
                return;
            }
        }
        if (t == null) return;
        boolean interrupted = false;
        while (true) {
            try {
                t.get();
                break;
            } catch (InterruptedException e) {
                interrupted = true;
            } catch (ExecutionException | CancellationException e) {
                break; // trainAndPublish handles its own failures
            }
        }
        if (interrupted) Thread.currentThread().interrupt();
    }

    private static ThreadPoolExecutor trainer() {
        var executor = new ThreadPoolExecutor(1, 1, 60, TimeUnit.SECONDS, new LinkedBlockingQueue<>(), r -> {
            var thread = new Thread(r, "jvector-streaming-training");
            thread.setDaemon(true);
            return thread;
        });
        executor.allowCoreThreadTimeOut(true);
        return executor;
    }

    // ---------------------------------------------------------------------------------------------
    // Searching

    /**
     * The {@code topK} nearest vectors to {@code query}: a graph search for {@code rerankK} candidates with the
     * codes' scores, reranked with exact scores read from the caller's vectors; exact scores throughout while the
     * index has no codes.
     */
    @Override
    public SearchResult search(VectorFloat<?> query, int topK, int rerankK, Bits acceptOrds) {
        return search(searchScoreProviderFor(query), topK, rerankK, acceptOrds);
    }

    @Override
    public SearchScoreProvider searchScoreProviderFor(VectorFloat<?> query) {
        checkVector(query);
        Live<C> l = scores.live;
        if (l == null) return scores.exact.searchProviderFor(query);
        return withCodes(l.codes.precomputedScoreFunctionFor(query, similarity), query);
    }

    /** Scores of {@code query} by {@code score}, reranked with exact scores read from the caller's vectors. */
    protected final SearchScoreProvider withCodes(ScoreFunction.ApproximateScoreFunction score, VectorFloat<?> query) {
        return new DefaultSearchScoreProvider(score, vectors.get().rerankerFor(query, similarity));
    }

    // ---------------------------------------------------------------------------------------------
    // Accessors

    /** True once the index scores with its codes. */
    @Override
    public boolean hasModel() {
        return scores.live != null;
    }

    /** The published codes, or null while the index scores exactly. */
    protected final C liveCodes() {
        Live<C> l = scores.live;
        return l == null ? null : l.codes;
    }

    /** True while the model waits to train, trains, or the graph's vectors are encoded, in the background. */
    public boolean isTraining() {
        return training;
    }

    /**
     * Why the last background training failed, or null if none has failed or the index has since switched to codes.
     * After a failure the index keeps scoring exactly and trains again once more vectors have been added; see the class
     * comment.
     */
    public Throwable trainingFailure() {
        return trainingFailure;
    }

    /**
     * The mean of every vector added, kept as vectors arrive, so writing the index needs no pass over the vectors
     * to center them (as NVQ does); deleted vectors stay in it. Null before any vector was added.
     */
    public VectorFloat<?> mean() {
        return mean.mean();
    }

    /**
     * The running mean a model centers vectors on: of the vectors added, or for an index created to keep it, of the
     * COSINE vectors scaled to unit length. Null before any vector was added.
     */
    protected final VectorFloat<?> modelMean() {
        return unitMean != null ? unitMean.mean() : mean.mean();
    }

    /** The vectors {@link #modelMean} averages. */
    protected final long modelMeanCount() {
        return unitMean != null ? unitMean.count() : mean.count();
    }

    public VectorSimilarityFunction similarityFunction() {
        return similarity;
    }

    /** How long publishing the codes held inserts, in nanoseconds; 0 before then, and for an index with its model. */
    public long publishPauseNanos() {
        return publishPauseNanos;
    }

    /**
     * The heap allocated outside inserts since it was last reported, also moving native memory allocated since then to
     * {@link #takeNativeBytes}. Cheap unless a recount is due: when the codes are published, and on the inserts
     * {@link #recountDue} picks.
     */
    private long chargeOutsideInserts(int ordinal) {
        if (!chargesDue && !recountDue(ordinal)) return 0;
        synchronized (charges) {
            chargesDue = false;
            long heap = ownHeapBytes() + chargedScratchBytes() + (reservoir == null ? 0 : reservoir.ramBytesUsed())
                    + codedOutsideInserts;
            long nativeBytes = 0;
            Live<C> l = scores.live;
            Encoding<C> e = encoding;
            if (l != null) {
                heap += modelHeapBytes(l.codes);
                nativeBytes = nativeBytesUsed(l.codes);
            } else if (e != null) {
                // One code per node, as once the codes are published: the storage the codes have allocated beyond the
                // nodes holds the codes of later inserts, which report their own.
                heap += modelHeapBytes(e.codes) + e.encoded.ramBytesUsed()
                        + (long) builder.getGraph().size(0) * e.live.bytesPerCode;
                nativeBytes = nativeBytesUsed(e.codes);
            }
            long heapDelta = Math.max(0, heap - reportedHeap);
            reportedHeap += heapDelta;
            long nativeDelta = Math.max(0, nativeBytes - reportedNative);
            reportedNative += nativeDelta;
            if (nativeDelta > 0) pendingNative.addAndGet(nativeDelta);
            return heapDelta;
        }
    }

    /**
     * Native memory the index allocated, such as a model's native projections, since this was last called; the
     * caller charges it to whatever accounts for its off-heap memory. Heap is reported through {@link #add} instead.
     */
    public long takeNativeBytes() {
        return pendingNative.getAndSet(0);
    }

    /** Graph, codes, model and sample; the caller's vectors are not counted. */
    @Override
    public long ramBytesUsed() {
        return heapBytesUsed() + nativeBytesUsed();
    }

    /** The index itself, its running means (which grow by one set of sums per inserting thread) and what it retains. */
    private long ownHeapBytes() {
        return shallowBytes + mean.ramBytesUsed() + (unitMean == null ? 0 : unitMean.ramBytesUsed())
                + retainedHeapBytes();
    }

    /** The part of {@link #ramBytesUsed} on the Java heap: graph, codes, the model's heap and the sample. */
    public long heapBytesUsed() {
        long bytes = ownHeapBytes() + (reservoir == null ? 0 : reservoir.ramBytesUsed())
                + builder.getGraph().ramBytesUsed() + scratchBytes();
        Live<C> l = scores.live;
        if (l != null) return bytes + l.codes.ramBytesUsed() - nativeBytesUsed(l.codes);
        Encoding<C> e = encoding;
        return e == null ? bytes : bytes + encodingHeapBytes(e);
    }

    /** The heap of codes being filled before they are published: the codes, their model and which nodes have one. */
    private long encodingHeapBytes(Encoding<C> e) {
        return e.codes.ramBytesUsed() - nativeBytesUsed(e.codes) + e.encoded.ramBytesUsed();
    }

    /** The part of {@link #ramBytesUsed} in native memory: the model's, such as native projections. */
    public long nativeBytesUsed() {
        Live<C> l = scores.live;
        if (l != null) return nativeBytesUsed(l.codes);
        Encoding<C> e = encoding;
        return e == null ? 0 : nativeBytesUsed(e.codes);
    }
}
