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

import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.lang.ref.WeakReference;
import java.util.Arrays;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Scores diversity from PQ codes decoded once per prune. A prune compares each candidate with up to a few dozen
 * neighbors; scoring each pair from the codebooks reads both vectors' centroids at scattered positions, while this
 * decodes each vector once into a row of dense floats and compares rows. A candidate's first comparison decodes it in
 * the same pass. Scores equal the pair kernel's up to float rounding. Immutable and shared by building threads; each
 * thread decodes into its own scratch.
 */
final class PQDiversityDecoder {
    // A thread runs one prune at a time, so all decoders on a thread share one scratch: memory stays at the threads'
    // largest prunes, however many indexes are building. The thread holds it weakly and each decoder it pruned for
    // holds it strongly (see restart), so a thread's rows live as long as a build that uses them and no longer.
    private static final ThreadLocal<WeakReference<Scratch>> SCRATCH = new ThreadLocal<>();
    private static final int MAX_ROWS = 256;
    // Identifies the decoder a scratch's rows belong to, without the scratch keeping the decoder (and its vectors) alive.
    private static final AtomicLong IDS = new AtomicLong();

    private final long id = IDS.incrementAndGet();
    // The scratches of the live threads that pruned for this decoder, kept while it (and so its build) is reachable.
    private final Set<Scratch> scratches = ConcurrentHashMap.newKeySet();
    // How a thread's reusable score function reaches this decoder without keeping it (and its vectors) alive.
    private final WeakReference<PQDiversityDecoder> self = new WeakReference<>(this);
    private static final long SHALLOW_BYTES = RamUsageEstimator.shallowSizeOfInstance(PQDiversityDecoder.class);

    private final PQVectors vectors;
    // Which similarity, as flags: dot product when neither is set.
    private final boolean euclidean, cosine;
    // The model's padded codebook copy when this decoder was made. If an overlapping build on the same model releases
    // that copy, this decoder keeps it until its own build ends, while the model may make a new one.
    private final VectorFloat<?> codebooks;
    private final int clusterCount, width, subspaces, rowLength;

    private PQDiversityDecoder(PQVectors vectors, VectorSimilarityFunction similarity, int width) {
        var pq = vectors.pq;
        this.vectors = vectors;
        this.euclidean = similarity == VectorSimilarityFunction.EUCLIDEAN;
        this.cosine = similarity == VectorSimilarityFunction.COSINE;
        this.codebooks = pq.codebookLayout().codebooks;
        this.clusterCount = pq.getClusterCount();
        this.width = width;
        this.subspaces = pq.getSubspaceCount();
        // Rows are padded with zeros to a multiple of 64 floats, so any provider's row comparisons can run in whole
        // vectors; the padding adds nothing to a dot product or distance.
        this.rowLength = (subspaces * width + 63) & ~63;
    }

    /** A decoder for these vectors, or null when their codebooks don't support it (the pair kernel scores them). */
    static PQDiversityDecoder create(PQVectors vectors, VectorSimilarityFunction similarity) {
        var layout = vectors.pq.codebookLayout();
        int width = layout.minWidth;
        // Only layouts of one width: subspace m's centroid c starts at (clusterCount * m + c) * width. A layout padded
        // for mixed widths has the padded width, and its zeros add nothing to norms, dot products or distances.
        if (width != layout.maxWidth || !VectorUtil.pqDecodeSupported(width)) return null;
        return new PQDiversityDecoder(vectors, similarity, width);
    }

    /** This decoder alone: its codebooks and vectors belong to the PQVectors, and its rows to the building threads. */
    long ramBytesUsed() {
        return SHALLOW_BYTES;
    }

    /** Forgets the decoded vectors, so a prune never reads a code that changed after an earlier one decoded it. */
    void reset() {
        restart(scratch());
    }

    /** Starts the scratch over for this decoder, keeping it for as long as this decoder lives. */
    private void restart(Scratch scratch) {
        if (scratch.owner != id && scratches.add(scratch)) forgetExitedThreads();
        scratch.reset(id, rowLength, subspaces * width);
    }

    /** Drops the scratches of threads that have exited; runs once per thread that joins this decoder. */
    private void forgetExitedThreads() {
        scratches.removeIf(s -> !s.thread.isAlive());
    }

    /** How many threads' scratches this decoder keeps. */
    int scratchCount() {
        return scratches.size();
    }

    /**
     * The thread's one score function, pointed at this candidate: a prune makes one per candidate, so none is allocated.
     * It is valid until the thread's next call, which repoints it.
     */
    ScoreFunction.ApproximateScoreFunction scoreFunctionFor(int candidate) {
        var function = scratch().function;
        function.decoder = self;
        function.candidate = candidate;
        return function;
    }

    /** This thread's scratch: see {@link #missingScratch} when its thread-local entry is gone. */
    private Scratch scratch() {
        var ref = SCRATCH.get();
        Scratch scratch = ref == null ? null : ref.get();
        return scratch != null ? scratch : missingScratch();
    }

    /**
     * The thread's scratch when its thread-local entry is gone. A pool may erase its threads' locals between tasks (the
     * JDK 25 common pool does), so this decoder's own scratch for the thread is taken back first: otherwise every erase
     * would make a new one, which this decoder would also keep until the thread exits. Once no build holds the
     * scratch, it is made again.
     */
    private Scratch missingScratch() {
        var thread = Thread.currentThread();
        Scratch scratch = null;
        for (var s : scratches) {
            if (s.thread == thread) {
                scratch = s;
                break;
            }
        }
        if (scratch == null) scratch = new Scratch();
        SCRATCH.set(new WeakReference<>(scratch));
        return scratch;
    }

    private float similarity(Scratch scratch, int candidate, int other) {
        assert scratch.thread == Thread.currentThread() : "a diversity score function is used only on the thread that created it";
        // Rows belong to one decoder: score functions from different decoders may be used in turn on one thread. Callers
        // that never mark prunes also start over here once the rows would outgrow MAX_ROWS (a comparison adds up to two).
        if (scratch.owner != id || scratch.rowCount + 2 > MAX_ROWS) restart(scratch);
        scratch.reserve(2);
        int o = row(scratch, other);
        int c = scratch.find(candidate);
        if (c < 0) {
            c = scratch.add(candidate);
            float[] compared = scratch.compared;
            float dot = VectorUtil.pqDecodeAndCompare(codebooks, clusterCount, width, subspaces, vectors.getChunk(candidate),
                    vectors.getOffsetInChunk(candidate), scratch.rows, c * rowLength, o * rowLength, compared);
            if (cosine) scratch.inverseNorms[c] = (float) (1 / Math.sqrt(compared[0]));
            return euclidean ? 1 / (1 + compared[1]) : score(scratch, dot, c, o);
        }
        if (euclidean) {
            return 1 / (1 + VectorUtil.pqScratchSquareDistance(scratch.rows, c * rowLength, o * rowLength, rowLength));
        }
        return score(scratch, VectorUtil.pqScratchDot(scratch.rows, c * rowLength, o * rowLength, rowLength), c, o);
    }

    // Same scaling as PQVectors.diversityFunctionFor's pair-kernel scores.
    private float score(Scratch scratch, float dot, int c, int o) {
        if (!cosine) return (1 + dot) / 2;
        return (1 + dot * scratch.inverseNorms[c] * scratch.inverseNorms[o]) / 2;
    }

    /** The row holding node, decoding it first if needed. */
    private int row(Scratch scratch, int node) {
        int r = scratch.find(node);
        if (r >= 0) return r;
        r = scratch.add(node);
        float norm = VectorUtil.pqDecode(codebooks, clusterCount, width, subspaces, vectors.getChunk(node),
                vectors.getOffsetInChunk(node), scratch.rows, r * rowLength);
        if (cosine) scratch.inverseNorms[r] = (float) (1 / Math.sqrt(norm));
        return r;
    }

    /** One thread's decoded rows, and an open-addressing map from node to row valid only for the current prune. */
    /** A thread's reusable score function (see scoreFunctionFor). */
    private static final class RowScore implements ScoreFunction.ApproximateScoreFunction {
        final Scratch scratch;
        WeakReference<PQDiversityDecoder> decoder;
        int candidate;

        RowScore(Scratch scratch) {
            this.scratch = scratch;
        }

        @Override
        public float similarityTo(int other) {
            return decoder.get().similarity(scratch, candidate, other);
        }
    }

    private static final class Scratch {
        final Thread thread = Thread.currentThread(); // ThreadLocal creates each scratch on the thread that owns it
        final RowScore function = new RowScore(this);
        final float[] compared = new float[2];
        long owner;
        int rowLength, decodedLength, rowCount, capacity, floats;
        Object rows; // the provider's decode scratch (VectorUtil.pqDecodeScratch): floats floats, capacity rows of rowLength
        // Set when the rows' memory was last filled under another layout: new rows then clear their own padding.
        boolean reused;
        float[] inverseNorms = new float[0];
        // Power-of-two length; a slot is in use only while its stamp equals the current prune.
        int[] slotNodes = new int[2], slotRows = new int[2], slotPrunes = new int[2];
        int prune = 1;

        void reset(long owner, int rowLength, int decodedLength) {
            this.owner = owner;
            if (rowLength != this.rowLength || decodedLength != this.decodedLength) {
                // A thread that takes turns between builds of different layouts keeps one block of memory: the new
                // layout fits what rows it can, and each row it adds clears its padding (see add).
                this.rowLength = rowLength;
                this.decodedLength = decodedLength;
                capacity = rows == null ? 0 : Math.min(floats / rowLength, inverseNorms.length);
                reused = rows != null;
            }
            rowCount = 0;
            if (prune == Integer.MAX_VALUE) {
                // Never let a stamp from an old prune match a new one.
                Arrays.fill(slotPrunes, 0);
                prune = 0;
            }
            prune++;
        }

        /**
         * Room for n more rows. Growing forgets this prune's rows (they are decoded again on use), so it happens only
         * before a comparison reads any.
         */
        void reserve(int n) {
            if (rowCount + n <= capacity) return;
            // The next power of two that fits, so prunes within MAX_ROWS never hold more than MAX_ROWS rows.
            int grown = Math.max(64, Integer.highestOneBit(rowCount + n - 1) << 1);
            floats = grown * rowLength;
            rows = VectorUtil.pqDecodeScratch(floats);
            reused = false;
            inverseNorms = new float[grown];
            slotNodes = new int[2 * grown];
            slotRows = new int[2 * grown];
            slotPrunes = new int[2 * grown];
            capacity = grown;
            rowCount = 0;
            prune = 1;
        }

        int find(int node) {
            int mask = slotNodes.length - 1;
            for (int i = mix(node) & mask; slotPrunes[i] == prune; i = (i + 1) & mask) {
                if (slotNodes[i] == node) return slotRows[i];
            }
            return -1;
        }

        /** A new row for a node not yet in this prune's map; reserve() has made room. */
        int add(int node) {
            int mask = slotNodes.length - 1, i = mix(node) & mask;
            while (slotPrunes[i] == prune) i = (i + 1) & mask;
            slotNodes[i] = node;
            slotRows[i] = rowCount;
            slotPrunes[i] = prune;
            // Memory filled under another layout may hold values where this row has padding, which must be zero.
            if (reused) VectorUtil.pqScratchClear(rows, rowCount * rowLength + decodedLength, rowLength - decodedLength);
            return rowCount++;
        }

        private static int mix(int node) {
            return node * 0x9E3779B9;
        }
    }
}
