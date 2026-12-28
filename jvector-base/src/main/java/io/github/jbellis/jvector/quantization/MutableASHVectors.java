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

package io.github.jbellis.jvector.quantization;

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.PreparedQuery;
import io.github.jbellis.jvector.graph.similarity.QueryPreparer;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorUtilSupport;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * ASH codes for an index that grows while it is built and searched, all encoded with one model.
 *
 * <p><b>Pages.</b> Codes are kept in pages of a fixed power-of-two number of vectors. A page holds its vectors'
 * codes, their decoded headers and the centered offsets symmetric scoring needs. Stored data never moves: adding a
 * vector writes into its page, and the page table only grows.</p>
 *
 * <p><b>Concurrency.</b> Vectors may be added from many threads, each ordinal once. A vector may be scored once its
 * addition happens-before the scoring, for example because the adding thread then inserted the ordinal into a
 * concurrent graph in which the scoring thread found it. Ordinals should be dense; a missing ordinal scores as an
 * all-zero code.</p>
 *
 * <p>The model has one landmark. Scores are bit-for-bit those of {@link ASHVectors} with the same codes.</p>
 */
@Experimental
public final class MutableASHVectors implements MutableCompressedVectors<VectorFloat<?>> {
    /** Target page size in bytes; pages stay under G1's smallest humongous threshold. */
    static final int DEFAULT_PAGE_BYTES = 256 << 10;
    /**
     * Most vectors per page. Pages are allocated whole, so this bounds the memory allocated ahead of the vectors
     * added; small codes would otherwise fit tens of thousands to a page.
     */
    static final int MAX_VECTORS_PER_PAGE = 1024;
    private static final VarHandle PAGE = MethodHandles.arrayElementVarHandle(Page[].class);
    private static final VectorUtilSupport VU = VectorizationProvider.getInstance().getVectorUtilSupport();

    private final int originalDimension;
    private final int quantizedDim;
    private final int bits;
    private final int signWords;
    private final int bodyBytes;
    private final int pageShift;
    private final int pageMask;
    private final boolean simdSymmetric;

    private final Model model;

    /** The page table; replaced (never shrunk) under the lock when it grows. */
    private volatile Page[] pages = new Page[4];
    /** One past the highest ordinal set. */
    private final AtomicInteger size = new AtomicInteger();
    private volatile long ramBytesUsed;

    private final ThreadLocal<AsymmetricHashing.QuantizedVector> scratch;

    /** The model and what scoring with it needs, prepared once. */
    static final class Model {
        final AsymmetricHashing ash;
        final ASHScorer scorer;
        final float landmarkDot;
        final AsymmetricHashing.QuantizedVector zero;
        final float zeroCenteredOffset;

        Model(AsymmetricHashing ash) {
            this.ash = ash;
            this.scorer = new ASHScorer(ash);
            this.landmarkDot = ash.symmetricLandmarkTerm(0, 0);
            this.zero = AsymmetricHashing.QuantizedVector.createEmpty(ash.quantizedDim, ash.bitsPerDimension);
            this.zeroCenteredOffset = ash.centeredOffset(zero);
        }
    }

    /** A page of codes; each slot is written once, when its vector is added. */
    static final class Page {
        final long[] signs;
        final byte[] body;
        final float[] scales;
        final float[] offsets;
        final float[] centered;
        final byte[] landmarks;

        Page(int vectors, int signWords, int bodyBytes) {
            this.signs = signWords == 0 ? null : new long[vectors * signWords];
            this.body = bodyBytes == 0 ? null : new byte[vectors * bodyBytes];
            this.scales = new float[vectors];
            this.offsets = new float[vectors];
            this.centered = new float[vectors];
            this.landmarks = new byte[vectors];
        }

        long bytes() {
            return RamUsageEstimator.shallowSizeOfInstance(Page.class)
                    + (signs == null ? 0 : RamUsageEstimator.sizeOf(signs)) + (body == null ? 0 : RamUsageEstimator.sizeOf(body))
                    + RamUsageEstimator.sizeOf(scales) + RamUsageEstimator.sizeOf(offsets)
                    + RamUsageEstimator.sizeOf(centered) + RamUsageEstimator.sizeOf(landmarks);
        }
    }

    /** An empty collection whose vectors will be encoded with {@code ash}. */
    public MutableASHVectors(AsymmetricHashing ash) {
        this(ash, DEFAULT_PAGE_BYTES);
    }

    /** As {@link #MutableASHVectors(AsymmetricHashing)} with a chosen page size; tests use small pages. */
    MutableASHVectors(AsymmetricHashing ash, int pageBytes) {
        Objects.requireNonNull(ash, "ash");
        if (ash.landmarkCount != 1) throw new IllegalArgumentException("Growable ASH codes need one landmark");
        this.originalDimension = ash.originalDimension;
        this.quantizedDim = ash.quantizedDim;
        this.bits = ash.bitsPerDimension;
        this.signWords = AsymmetricHashing.QuantizedVector.signWordsForDims(quantizedDim, bits);
        this.bodyBytes = AsymmetricHashing.QuantizedVector.bodyBytesForDims(quantizedDim, bits);
        int stride = Math.max(1, Math.max(signWords * Long.BYTES, bodyBytes));
        this.pageShift = 31 - Integer.numberOfLeadingZeros(Math.max(1, Math.min(MAX_VECTORS_PER_PAGE, pageBytes / stride)));
        this.pageMask = (1 << pageShift) - 1;
        this.simdSymmetric = VU.supportsAshSymmetricScoring() && (bits == 1 || VU.supportsAshSymmetricDotAt());
        this.model = new Model(ash);
        this.scratch = ThreadLocal.withInitial(() ->
                AsymmetricHashing.QuantizedVector.createEmpty(quantizedDim, bits));
        this.ramBytesUsed = RamUsageEstimator.shallowSizeOfInstance(MutableASHVectors.class)
                + RamUsageEstimator.shallowSizeOf(pages);
    }

    // ---------------------------------------------------------------------------------------------
    // Model

    /** The model every vector is encoded with. */
    @Override
    public AsymmetricHashing getCompressor() {
        return model.ash;
    }

    /** The similarity the model was trained for, which every scorer of this collection uses. */
    @Override
    public VectorSimilarityFunction similarityFunction() {
        return model.ash.similarityFunction();
    }

    // ---------------------------------------------------------------------------------------------
    // Pages

    /** Fast path for an already-published page; acquire ensures the page's fields are seen initialized. */
    private Page publishedPage(int node) {
        Page[] t = pages;
        int p = node >>> pageShift;
        return p < t.length ? (Page) PAGE.getAcquire(t, p) : null;
    }

    /** The page holding {@code node}, or null if none was created. Acquire, so a new page is seen whole. */
    private Page page(int node) {
        Page page = publishedPage(node);
        return page != null ? page : pageSlow(node >>> pageShift);
    }

    private synchronized Page pageSlow(int p) {
        Page[] t = pages;
        return p < t.length ? t[p] : null;
    }

    /** Creates the page for {@code ordinal} if needed. Returns the retained byte growth. */
    private long ensurePage(int ordinal) {
        if (ordinal < 0 || ordinal == Integer.MAX_VALUE) {
            throw new IndexOutOfBoundsException("Ordinal must be between 0 and Integer.MAX_VALUE - 1: " + ordinal);
        }
        return publishedPage(ordinal) == null ? allocatePages(ordinal >>> pageShift) : 0;
    }

    /** Creates page {@code p}, and pages before it, if needed. Returns the retained byte growth. */
    private synchronized long allocatePages(int p) {
        Page[] t = pages;
        if (p < t.length && t[p] != null) return 0;
        long beforeBytes = ramBytesUsed;
        if (p >= t.length) {
            long length = t.length;
            while (length <= p) length *= 2; // a long, as an int would overflow once p reaches 2^30
            long before = RamUsageEstimator.shallowSizeOf(t);
            t = Arrays.copyOf(t, (int) Math.min(length, Integer.MAX_VALUE));
            ramBytesUsed += RamUsageEstimator.shallowSizeOf(t) - before;
        }
        for (int i = 0; i <= p; i++) {
            if (t[i] == null) {
                Page created = new Page(pageMask + 1, signWords, bodyBytes);
                ramBytesUsed += created.bytes();
                PAGE.setRelease(t, i, created);
            }
        }
        pages = t;
        return ramBytesUsed - beforeBytes;
    }

    /** Writes a code into its slot of {@code page}. */
    private void store(Page page, int slot, AsymmetricHashing.QuantizedVector code, float centered) {
        if (signWords != 0) System.arraycopy(code.binaryVector, 0, page.signs, slot * signWords, signWords);
        if (bodyBytes != 0) System.arraycopy(code.extraBits, 0, page.body, slot * bodyBytes, bodyBytes);
        page.scales[slot] = code.scale;
        page.offsets[slot] = code.offset;
        page.centered[slot] = centered;
        page.landmarks[slot] = code.landmark;
    }

    private void extendSize(int ordinal) {
        int n;
        while ((n = size.get()) <= ordinal && !size.compareAndSet(n, ordinal + 1)) {
            // another writer raised it
        }
    }

    /** Encodes {@code vector} and stores the code at {@code ordinal}. */
    @Override
    public long encodeAndSet(int ordinal, VectorFloat<?> vector) {
        long growth = ensurePage(ordinal);
        Page page = page(ordinal);
        var code = scratch.get();
        float centered = model.ash.encodeToWithCenteredOffset(vector, code);
        store(page, ordinal & pageMask, code, centered);
        extendSize(ordinal);
        return growth;
    }

    /** Stores the all-zero code, the code of a missing vector, at {@code ordinal}. */
    @Override
    public long setZero(int ordinal) {
        long growth = ensurePage(ordinal);
        Page page = page(ordinal);
        store(page, ordinal & pageMask, model.zero, model.zeroCenteredOffset);
        extendSize(ordinal);
        return growth;
    }

    /** Pages created so far. */
    public int pageCount() {
        Page[] t = pages;
        int n = 0;
        while (n < t.length && PAGE.getAcquire(t, n) != null) n++;
        return n;
    }

    /** Vectors per page. */
    public int vectorsPerPage() {
        return pageMask + 1;
    }

    /** The memory one vector's code takes in a page: its sign words, body bytes, scale, offsets and landmark. */
    public long bytesPerVector() {
        return (long) signWords * Long.BYTES + bodyBytes + 3L * Float.BYTES + Byte.BYTES;
    }

    @Override
    public int count() {
        return size.get();
    }

    // ---------------------------------------------------------------------------------------------
    // Query scoring

    @Override
    public ScoreFunction.AdaptiveApproximateScoreFunction scoreFunctionFor(VectorFloat<?> query,
                                                                          VectorSimilarityFunction similarityFunction) {
        getCompressor().checkSimilarity(similarityFunction);
        return new QueryScoreFunction(prepare(model, query));
    }

    @Override
    public ScoreFunction.AdaptiveApproximateScoreFunction precomputedScoreFunctionFor(VectorFloat<?> query,
                                                                                     VectorSimilarityFunction similarityFunction) {
        return scoreFunctionFor(query, similarityFunction);
    }

    /**
     * A preparer for queries to this collection: it projects queries, several at once when they arrive together, so
     * {@link #scoreFunctionFor(PreparedQuery)} scores without projecting again. Queued search uses it to prepare
     * waiting queries in one batch.
     */
    public QueryPreparer queryPreparer() {
        return new ASHQueryPreparer(getCompressor());
    }

    /**
     * As {@link #scoreFunctionFor(VectorFloat, VectorSimilarityFunction)} in the collection's similarity, for a query
     * prepared by
     * a {@link #queryPreparer} of this collection; the score function borrows the prepared state until its search
     * ends.
     */
    public ScoreFunction.AdaptiveApproximateScoreFunction scoreFunctionFor(PreparedQuery query) {
        if (!(query instanceof ASHQueryPreparer.State))
            throw new IllegalArgumentException("Prepared query belongs to another kind of index");
        var ash = ((ASHQueryPreparer.State) query).ash;
        if (ash != model.ash)
            throw new IllegalArgumentException("Prepared query belongs to a model this collection does not use");
        return new QueryScoreFunction(prepare(model, ASHQueryPreparer.state(ash, query, true).prepared));
    }

    /** A prepared query: the same arithmetic {@link ASHVectors} uses for the model's codes. */
    private abstract static class ModelQuery {
        abstract float similarityTo(Page page, int slot);

        abstract float dotProductBound();
    }

    /** Through the model's code scorer, as {@link ASHVectors} scores multibit codes and forced-scalar 1-bit codes. */
    private final class CodeScorerQuery extends ModelQuery {
        private final ASHScorer.CodeScorer f;
        private final ASHScoreScale scale;
        private final float bound;

        CodeScorerQuery(Model m, VectorFloat<?> query) {
            this(m, m.scorer.precomputeQuery(query));
        }

        CodeScorerQuery(Model m, ASHScorer.QueryPrecompute qp) {
            scale = m.ash.scores();
            f = m.scorer.codeScorerFor(qp);
            bound = m.scorer.dotProductBound(qp);
        }

        @Override
        float similarityTo(Page page, int slot) {
            return scale.similarity(f.dot(page.signs, slot * signWords, page.body, slot * bodyBytes,
                    page.scales[slot], page.offsets[slot], page.landmarks[slot] & 0xFF));
        }

        @Override
        float dotProductBound() {
            return bound;
        }
    }

    /** The masked-add kernel over sign words, as {@link ASHVectors} scores 1-bit codes when the backend has it. */
    private final class MaskedAddQuery extends ModelQuery {
        private final float[] qProj;
        private final float sumQProj;
        private final float dotQMu;
        private final float bound;
        private final ASHScoreScale scale;
        private final int words = AsymmetricHashing.QuantizedVector.wordsForDims(quantizedDim);

        MaskedAddQuery(Model m, VectorFloat<?> query) {
            scale = m.ash.scores();
            float[] q = new float[originalDimension];
            query = m.ash.loadQuery(query, q, null);
            qProj = new float[quantizedDim];
            m.ash.stiefelTransform.projectQuery(q, qProj);
            sumQProj = ASHScorer.sum(qProj);
            dotQMu = m.ash.queryLandmarkTerm(query, 0);
            bound = bound(m, (float) Math.sqrt(VectorUtil.dotProduct(query, query)));
        }

        MaskedAddQuery(Model m, ASHScorer.QueryPrecompute qp) {
            scale = m.ash.scores();
            qProj = qp.qProj;
            sumQProj = qp.sumQProj;
            dotQMu = qp.dotQMuByLandmark[0];
            bound = bound(m, qp.queryNorm);
        }

        private float bound(Model m, float norm) {
            float maxNorm = m.ash.maxEncodedNorm();
            return (Float.isNaN(norm) ? maxNorm : norm) * maxNorm;
        }

        @Override
        float similarityTo(Page page, int slot) {
            float maskedAdd = VU.ashMaskedAdd_512(qProj, 0, page.signs, slot * signWords, quantizedDim, words);
            return scale.similarity(page.scales[slot] * (2f * maskedAdd - sumQProj) + dotQMu + page.offsets[slot]);
        }

        @Override
        float dotProductBound() {
            return bound;
        }
    }

    /** The query path {@link ASHVectors} would use for {@code m}'s codes, in {@code m}'s similarity. */
    private ModelQuery prepare(Model m, VectorFloat<?> query) {
        return maskedAdd() ? new MaskedAddQuery(m, query) : new CodeScorerQuery(m, query);
    }

    /** As {@link #prepare(Model, VectorFloat)}, from a query already prepared for {@code m}. */
    private ModelQuery prepare(Model m, ASHScorer.QueryPrecompute qp) {
        return maskedAdd() ? new MaskedAddQuery(m, qp) : new CodeScorerQuery(m, qp);
    }

    /** Whether 1-bit codes are scored with the masked-add kernel, as {@link ASHVectors} scores them. */
    private boolean maskedAdd() {
        if (bits != 1) return false;
        var kernel = ASHVectors.AshSingleKernel.fromProperty();
        boolean simd = kernel != ASHVectors.AshSingleKernel.SCALAR && VU.supportsAshMaskedLoad();
        if (kernel == ASHVectors.AshSingleKernel.SIMD && !simd)
            throw new IllegalStateException("ASH single-vector SIMD is unavailable on " + VU.getClass().getName());
        return simd;
    }

    /** Scores a query, prepared once, against each node's code. */
    private final class QueryScoreFunction implements ScoreFunction.AdaptiveApproximateScoreFunction {
        private final ModelQuery prepared;

        QueryScoreFunction(ModelQuery prepared) {
            this.prepared = prepared;
        }

        @Override
        public float similarityTo(int node) {
            return prepared.similarityTo(page(node), node & pageMask);
        }

        @Override
        public float dotProductBound() {
            return prepared.dotProductBound();
        }

        @Override
        public VectorSimilarityFunction similarityFunction() {
            return MutableASHVectors.this.similarityFunction();
        }

        @Override
        public boolean isExact() {
            return false;
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Symmetric (code-to-code) scoring

    /** Scores node {@code a}'s code against other nodes' codes. */
    ScoreFunction.AdaptiveApproximateScoreFunction symmetricFunctionFor(int a) {
        return new SymmetricScoreFunction(a, page(a));
    }

    /** Per-thread buffer that batch scoring gathers codes into; it grows to the largest batch. */
    private static final ThreadLocal<byte[][]> GATHER = ThreadLocal.withInitial(() -> new byte[][]{new byte[0]});

    private static byte[] gather(int bytes) {
        byte[][] holder = GATHER.get();
        if (holder[0].length < bytes) holder[0] = new byte[Math.max(bytes, 2 * holder[0].length)];
        return holder[0];
    }

    private final class SymmetricScoreFunction implements ScoreFunction.AdaptiveApproximateScoreFunction {
        private final Page source;
        private final int sourceSlot;
        private final ASHScoreScale scoreScale;
        private final float scale;
        private final float centered;
        private final boolean batch;

        SymmetricScoreFunction(int node, Page source) {
            this.source = source;
            this.sourceSlot = node & pageMask;
            this.scoreScale = model.ash.scores();
            this.scale = source.scales[sourceSlot];
            this.centered = source.centered[sourceSlot];
            this.batch = simdSymmetric && bits != 1 && VU.supportsAshSymmetricDotRows();
        }

        private float codeDot(Page target, int slot) {
            if (simdSymmetric) {
                return bits == 1
                        ? VU.ashSymmetricBinaryDotAt(source.signs, sourceSlot * signWords, target.signs, slot * signWords, quantizedDim)
                        : VU.ashSymmetricDotAt(source.body, sourceSlot * bodyBytes, target.body, slot * bodyBytes, quantizedDim, bits);
            }
            return ASHSymmetricScorer.codeDot(source.signs, sourceSlot * signWords, source.body, sourceSlot * bodyBytes,
                    target.signs, slot * signWords, target.body, slot * bodyBytes, quantizedDim, bits);
        }

        @Override
        public float similarityTo(int target) {
            Page page = page(target);
            int slot = target & pageMask;
            float dot = (scale * page.scales[slot]) * codeDot(page, slot)
                    + (centered + page.centered[slot]) + model.landmarkDot;
            return similarity(dot);
        }

        /** The similarity of an estimated dot product. */
        private float similarity(float dot) {
            return scoreScale.similarity(dot);
        }

        @Override
        public VectorSimilarityFunction similarityFunction() {
            return model.ash.similarityFunction();
        }

        @Override
        public boolean supportsBatchScoring() {
            return batch;
        }

        /** Gathers the codes into one buffer and scores them in one call; same scores as one at a time. */
        @Override
        public void similarityTo(int[] nodes, int count, float[] scores) {
            // Without the rows kernel (1-bit codes, or no SIMD), score one at a time.
            if (!batch) {
                for (int i = 0; i < count; i++) scores[i] = similarityTo(nodes[i]);
                return;
            }
            byte[] rows = gather(count * bodyBytes);
            Page[] targets = new Page[count];
            for (int i = 0; i < count; i++) {
                Page page = page(nodes[i]);
                targets[i] = page;
                System.arraycopy(page.body, (nodes[i] & pageMask) * bodyBytes, rows, i * bodyBytes, bodyBytes);
            }
            VU.ashSymmetricDotRows(source.body, sourceSlot * bodyBytes, rows, bodyBytes, count, quantizedDim, bits,
                    scores);
            for (int i = 0; i < count; i++) {
                Page page = targets[i];
                int slot = nodes[i] & pageMask;
                float dot = (scale * page.scales[slot]) * scores[i] + (centered + page.centered[slot])
                        + model.landmarkDot;
                scores[i] = similarity(dot);
            }
        }
    }

    @Override
    public ScoreFunction.AdaptiveApproximateScoreFunction diversityFunctionFor(int node, VectorSimilarityFunction similarityFunction) {
        getCompressor().checkSimilarity(similarityFunction);
        return symmetricFunctionFor(node);
    }

    /** Graph construction scoring over these codes, code to code. */
    public BuildScoreProvider buildScoreProvider() {
        return new BuildScoreProvider() {
            @Override
            public boolean isExact() {
                return false;
            }

            @Override
            public VectorSimilarityFunction similarityFunction() {
                return MutableASHVectors.this.similarityFunction();
            }

            @Override
            public VectorFloat<?> approximateCentroid() {
                return model.ash.landmarks[0].copy();
            }

            @Override
            public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
                return new DefaultSearchScoreProvider(scoreFunctionFor(vector, similarityFunction()));
            }

            @Override
            public SearchScoreProvider searchProviderFor(int node) {
                float m = model.ash.maxEncodedNorm();
                return new DefaultSearchScoreProvider(symmetricFunctionFor(node), null,
                        similarityFunction(), m * m);
            }

            @Override
            public SearchScoreProvider diversityProviderFor(int node) {
                return searchProviderFor(node);
            }
        };
    }

    // ---------------------------------------------------------------------------------------------
    // Snapshots and accounting

    /** A fixed copy of every vector added so far, in ordinal order. */
    public ASHVectors snapshot() {
        int n = count();
        int[] identity = new int[n];
        for (int i = 0; i < n; i++) identity[i] = i;
        return snapshot(identity);
    }

    /**
     * A fixed copy holding the vector at ordinal {@code newToOld[i]} at position {@code i}, for writing an index
     * whose ordinals were renumbered. An entry of {@link OrdinalMapper#OMITTED} marks a hole in the new ordinal
     * space and gets the all-zero code, as {@link #setZero} stores.
     */
    public ASHVectors snapshot(int[] newToOld) {
        Model m = model;
        var codes = ASHCodes.allocate(newToOld.length, quantizedDim, bits);
        float[] centered = new float[newToOld.length];
        var code = AsymmetricHashing.QuantizedVector.createEmpty(quantizedDim, bits);
        int n = count();
        for (int i = 0; i < newToOld.length; i++) {
            if (newToOld[i] == OrdinalMapper.OMITTED) {
                codes.set(i, m.zero);
                centered[i] = m.zeroCenteredOffset;
                continue;
            }
            int old = Objects.checkIndex(newToOld[i], n);
            Page page = page(old);
            int slot = old & pageMask;
            if (signWords != 0) System.arraycopy(page.signs, slot * signWords, code.binaryVector, 0, signWords);
            if (bodyBytes != 0) System.arraycopy(page.body, slot * bodyBytes, code.extraBits, 0, bodyBytes);
            code.scale = page.scales[slot];
            code.offset = page.offsets[slot];
            code.landmark = page.landmarks[slot];
            codes.set(i, code);
            centered[i] = page.centered[slot];
        }
        return new ASHVectors(m.ash, codes, centered);
    }

    /** A copy of the stored code at {@code ordinal}. */
    public AsymmetricHashing.QuantizedVector get(int ordinal) {
        Objects.checkIndex(ordinal, count());
        Page page = page(ordinal);
        int slot = ordinal & pageMask;
        var code = AsymmetricHashing.QuantizedVector.createEmpty(quantizedDim, bits);
        if (signWords != 0) System.arraycopy(page.signs, slot * signWords, code.binaryVector, 0, signWords);
        if (bodyBytes != 0) System.arraycopy(page.body, slot * bodyBytes, code.extraBits, 0, bodyBytes);
        code.scale = page.scales[slot];
        code.offset = page.offsets[slot];
        code.landmark = page.landmarks[slot];
        return code;
    }

    /** Writes a {@link #snapshot()}. */
    @Override
    public void write(IndexWriter out, int version) throws IOException {
        snapshot().write(out, version);
    }

    /** Writes a {@link #snapshot(int[])} for an index whose ordinals were renumbered as it was written. */
    @Override
    public void write(IndexWriter out, int version, int[] newToOld) throws IOException {
        RenumberedOrder.check(newToOld, count());
        snapshot(newToOld).write(out, version);
    }

    @Override
    public int getOriginalSize() {
        return originalDimension * Float.BYTES;
    }

    @Override
    public int getCompressedSize() {
        return model.ash.compressedVectorSize();
    }

    /** Pages, page table, model and this object. Does not allocate. */
    @Override
    public long ramBytesUsed() {
        return ramBytesUsed + model.ash.ramBytesUsed();
    }

    /** The part of {@link #ramBytesUsed} held in native memory: the model's native projections. */
    public long nativeBytesUsed() {
        return model.ash.nativeBytesUsed();
    }

    /** The heap the model uses, which pages of codes do not include. */
    public long modelHeapBytes() {
        return model.ash.ramBytesUsed() - model.ash.nativeBytesUsed();
    }

    @Override
    public String toString() {
        return "MutableASHVectors{count=" + count() + ", model=" + model.ash + '}';
    }
}
