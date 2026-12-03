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

import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.similarity.PreparedQuery;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.quantization.ASHQueryPreparer;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import java.io.IOException;
import java.lang.reflect.Field;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.*;
import java.util.concurrent.ForkJoinPool;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.types.FloatArray;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import sun.misc.Unsafe;

/**
 * The merged upper layers (levels 1 and above): adjacency and vectors of every upper-layer node,
 * so region keys and cells can be assigned by a greedy descent and a beam over the hierarchy
 * without touching a source file per query. Levels 2 and above are resident; the level-1 vectors,
 * the bulk of the hierarchy, sit on a read-only file mapping, one row per position, so they are
 * page cache rather than a fixed heap cost. The compactor fills the levels.
 */
final class HubMap implements AutoCloseable {
    private static final Logger log = LoggerFactory.getLogger(HubMap.class);
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final Unsafe UNSAFE = getUnsafe();
    /** A level-1 vector mapping chunk holds at most this many bytes (a MappedByteBuffer is int-indexed). */
    static final long LEVEL1_CHUNK_BYTES = 1L << 30;

    private static Unsafe getUnsafe() {
        try {
            Field f = Unsafe.class.getDeclaredField("theUnsafe");
            f.setAccessible(true);
            return (Unsafe) f.get(null);
        } catch (Exception e) {
            log.warn("HubMap can't acquire Unsafe access; the level-1 vector mapping will not be explicitly unmapped");
            return null;
        }
    }

    final VectorSimilarityFunction similarityFunction;
    final boolean cosine;
    final int dimension;
    final int topLevel;
    int entryNode;
    // per level (index 0 unused): node ids in ascending order, adjacency with stride degree[level] as
    // positions in the same level (-1 padded), and the nodes' vectors position-major, all indexed by
    // the node's position in nodes[level]. Everything is sized by the level's node count: a node id is
    // resolved to its position by binary search over nodes[level] (the beams never need it; they walk
    // positions), so no table grows with the total node count of the merge.
    final int[] degree;
    final int[][] nodes;
    final int[][] adjacency;
    final VectorFloat<?>[] vectors;
    final float[][] norms;          // COSINE only: |v| per position
    // The hubs as ASH codes, per level (see encodeHubs): the beams and descents then score a node's exact vector
    // against hub codes with the asymmetric kernel, in place of a float dot product per hub; null = exact vectors.
    AsymmetricHashing ash;
    private boolean ownsModel;        // the model is this map's (counted here), not the merge's
    ASHVectors[] codes;               // per level: the hubs' codes, scored by the model's per-code kernel
    // level-1 vectors: read-only file mapping, row = position, in chunks
    private MappedByteBuffer[] level1Chunks;
    private FloatBuffer[] level1Floats;
    private int level1ChunkRows;
    private Path level1File;

    HubMap(int topLevel, VectorSimilarityFunction similarityFunction, int dimension) {
        this.similarityFunction = similarityFunction;
        this.cosine = similarityFunction == VectorSimilarityFunction.COSINE;
        this.dimension = dimension;
        this.topLevel = topLevel;
        this.degree = new int[topLevel + 1];
        this.nodes = new int[topLevel + 1][];
        this.adjacency = new int[topLevel + 1][];
        this.vectors = new VectorFloat<?>[topLevel + 1];
        this.norms = new float[topLevel + 1][];
    }

    /** Rows scored per bulk call, the search path's batch (see {@code OnDiskGraphIndex.View.similarityTo}). */
    static final int BULK = 4;

    /** Per-thread query state. */
    final class Scorer {
        private final VectorFloat<?> query = vectorTypeSupport.createFloatVector(dimension);
        private float queryNorm;
        // ASH: the query rotated once per setQuery, and a score function per level over that preparation
        private ASHQueryPreparer preparer;
        private PreparedQuery prepared;          // the query rotated once per setQuery
        private ScoreFunction.ApproximateScoreFunction[] codeScores;
        // a mapped level-1 vector is copied out before scoring (the kernels take heap vectors)
        private final float[] row = new float[dimension];
        private final VectorFloat<?> rowVector = vectorTypeSupport.createFloatVector(row);
        private final Level1Rows rows = new Level1Rows();

        void setQuery(VectorFloat<?> q) {
            if (codes != null) {
                codePreparer().prepare(q, prepared);
                scoreCodes();
                return;
            }
            query.copyFrom(q, 0, 0, dimension);
            queryNorm = cosine ? (float) Math.sqrt(VectorUtil.dotProduct(q, q)) : 1f;
        }

        /** A query already rotated by the hubs' model, a row of the rotated vector store: hub codes only. */
        void setQueryProjected(VectorFloat<?> q) {
            if (codes == null) throw new IllegalStateException("a rotated query scores hub codes; the hubs are exact vectors");
            codePreparer().prepareProjected(q, prepared);
            scoreCodes();
        }

        private ASHQueryPreparer codePreparer() {
            if (preparer == null) {
                preparer = new ASHQueryPreparer(ash);
                prepared = preparer.newState();
                codeScores = new ScoreFunction.ApproximateScoreFunction[codes.length];
            }
            return preparer;
        }

        private void scoreCodes() {
            for (int level = 1; level < codes.length; level++) {
                codeScores[level] = codes[level] == null ? null : codes[level].scoreFunctionFor(prepared);
            }
        }

        // level-1 rows read for one bulk call, reused (as the on-disk view's bulk scoring reuses its targets)
        private float[][] bulkRows;
        private VectorFloat<?>[] bulkTargets;
        private final float[] bulkScores = new float[BULK];

        private void readRow(int position, float[] dst) {
            rows.into(position, dst);
        }

        /**
         * Scores of {@code count} positions of {@code level} into {@code results}, each equal to
         * {@link #score(int, int)} of that position. Level-1 rows are scored through the bulk kernels
         * ({@link VectorUtil#dotProduct(VectorFloat, VectorFloat[], int, float[])} and its siblings),
         * several rows per pass, as the search path scores an expansion's neighbours.
         */
        void scoreBulk(int level, int[] positions, int count, float[] results) {
            if (codes != null || level != 1 || level1Floats == null) {
                for (int i = 0; i < count; i++) results[i] = score(level, positions[i]);
                return;
            }
            if (bulkTargets == null) {
                bulkRows = new float[BULK][dimension];
                bulkTargets = new VectorFloat<?>[BULK];
                for (int j = 0; j < BULK; j++) bulkTargets[j] = vectorTypeSupport.createFloatVector(bulkRows[j]);
            }
            for (int i = 0; i < count; i += BULK) {
                int n = Math.min(BULK, count - i);
                for (int j = 0; j < n; j++) readRow(positions[i + j], bulkRows[j]);
                switch (similarityFunction) {
                    case EUCLIDEAN:
                        VectorUtil.squareL2Distance(query, bulkTargets, n, bulkScores);
                        for (int j = 0; j < n; j++) results[i + j] = -bulkScores[j];
                        break;
                    case COSINE:
                        VectorUtil.dotProduct(query, bulkTargets, n, bulkScores);
                        for (int j = 0; j < n; j++) results[i + j] = bulkScores[j] / Math.max(1e-12f, norms[level][positions[i + j]] * queryNorm);
                        break;
                    default:
                        VectorUtil.dotProduct(query, bulkTargets, n, bulkScores);
                        System.arraycopy(bulkScores, 0, results, i, n);
                }
            }
        }

        /**
         * Higher is closer. Comparable only among this scorer's scores: hub codes give the similarity on its own scale,
         * exact hubs a raw dot product, cosine or negative squared distance; the beams and descents only rank.
         */
        float score(int level, int position) {
            if (codes != null) {
                return codeScores[level].similarityTo(position);
            }
            VectorFloat<?> v = vectors[level];
            int o = position * dimension;
            if (level == 1 && level1Floats != null) {
                readRow(position, row);
                v = rowVector;
                o = 0;
            }
            switch (similarityFunction) {
                case EUCLIDEAN:
                    return -VectorUtil.squareL2Distance(query, 0, v, o, dimension);
                case COSINE:
                    return VectorUtil.dotProduct(query, 0, v, o, dimension) / Math.max(1e-12f, norms[level][position] * queryNorm);
                default:
                    return VectorUtil.dotProduct(query, 0, v, o, dimension);
            }
        }
    }

    Scorer scorer() {
        return new Scorer();
    }

    /**
     * Encodes every hub as an ASH code of {@code bitsPerDimension} bits per dimension: one model, trained on a sample
     * of the level-1 hubs, encodes every level. The scorers then estimate a node's similarity to a hub from the
     * node's exact vector and the hub's code (the asymmetric kernel, on the similarity's own scale), which decides
     * cells and probes as the exact scores did; the exact vectors stay for the walk's other uses.
     */
    void encodeHubs(AsymmetricHashing model, int bitsPerDimension, ForkJoinPool pool) throws IOException {
        long t0 = System.nanoTime();
        if (model != null) {
            // the merge's model, trained on its level-0 sample (the hubs are level-0 nodes too); bitsPerDimension is
            // the model's: the walk's rotated queries must meet hub codes in the same rotation
            ash = model;
            ownsModel = false;
        } else {
            ownsModel = true;
            int encodedBits = AsymmetricHashing.HEADER_BITS + bitsPerDimension * dimension;
            ash = AsymmetricHashing.initialize(new HubVectors(1), similarityFunction, AsymmetricHashing.ITQ, encodedBits, 1,
                                               bitsPerDimension, pool);
        }
        codes = new ASHVectors[topLevel + 1];
        long hubs = 0, codeBytes = 0;
        for (int level = 1; level <= topLevel; level++) {
            if (nodes[level] == null || nodes[level].length == 0) continue;
            codes[level] = ash.encodeAll(new HubVectors(level), pool);
            hubs += nodes[level].length;
            codeBytes += codes[level].ramBytesUsed();
        }
        log.info("Hub map: {} hubs encoded as {}-bit ASH codes ({} MB) in {} ms{}; the exact hub vectors are released", hubs,
                 ash.bitsPerDimension, codeBytes >> 20, (System.nanoTime() - t0) / 1_000_000,
                 model != null ? " with the merge's model" : "");
        // the scorers read the codes from here on: the mapped level-1 vectors, the heap levels and the norms go
        releaseLevel1Mapping();
        Arrays.fill(vectors, null);
        Arrays.fill(norms, null);
    }

    /** One level's hub vectors as value-shared vector values: each copy reads the mapped level-1 rows through its own views. */
    private final class HubVectors implements RandomAccessVectorValues {
        private final int level;
        private final VectorFloat<?> buffer = vectorTypeSupport.createFloatVector(dimension);
        private final Level1Rows rows = new Level1Rows();

        HubVectors(int level) {
            this.level = level;
        }

        @Override
        public int size() {
            return nodes[level].length;
        }

        @Override
        public int dimension() {
            return dimension;
        }

        @Override
        public VectorFloat<?> getVector(int position) {
            getVectorInto(position, buffer, 0);
            return buffer;
        }

        @Override
        public void getVectorInto(int position, VectorFloat<?> dst, int offset) {
            if (level == 1 && level1Floats != null) {
                rows.into(position, dst, offset);
            } else {
                dst.copyFrom(vectors[level], position * dimension, offset, dimension);
            }
        }

        @Override
        public boolean isValueShared() {
            return true;
        }

        @Override
        public RandomAccessVectorValues copy() {
            return new HubVectors(level);
        }
    }

    /**
     * One reader's views of the mapped level-1 rows: the views are created on first use and kept, and a row is copied
     * out in bulk. Not shared between threads, since a view carries the position of the row being read; every scorer
     * and every copy of the hub vectors holds its own.
     */
    private final class Level1Rows {
        private FloatBuffer[] views;
        private final float[] row = new float[dimension];
        private final VectorFloat<?> rowVector = vectorTypeSupport.createFloatVector(row);

        private FloatBuffer buffer(int position) {
            if (views == null) {
                views = new FloatBuffer[level1Floats.length];
                for (int i = 0; i < views.length; i++) views[i] = level1Floats[i].duplicate();
            }
            FloatBuffer b = views[position / level1ChunkRows];
            b.position((position % level1ChunkRows) * dimension);
            return b;
        }

        /** Row {@code position} into {@code dst}, which holds one row. */
        void into(int position, float[] dst) {
            buffer(position).get(dst);
        }

        /** Row {@code position} into {@code dst} at {@code offset}, straight into its array where it has one. */
        void into(int position, VectorFloat<?> dst, int offset) {
            FloatBuffer b = buffer(position);
            if (dst instanceof FloatArray) {
                b.get(((FloatArray) dst).array(), offset, dimension);
            } else {
                b.get(row);
                dst.copyFrom(rowVector, 0, offset, dimension);
            }
        }
    }

    /** Position of node id {@code node} in {@code level}, or -1 if the node is not on that level. */
    int position(int level, int node) {
        int[] ids = nodes[level];
        if (ids == null) return -1;
        int at = Arrays.binarySearch(ids, node);
        return at >= 0 ? at : -1;
    }

    /**
     * Greedy descent from the entry node down to level 1 under the scorer's current query.
     *
     * @return the level-1 node the descent lands on
     */
    int descend(Scorer scorer) {
        int current = entryNode;
        for (int level = topLevel; level >= 1; level--) {
            int position = position(level, current);
            if (position < 0) {
                break;
            }
            float currentScore = scorer.score(level, position);
            int stride = degree[level];
            int[] adj = adjacency[level];
            boolean improved = true;
            while (improved) {
                improved = false;
                for (int j = 0; j < stride; j++) {
                    int neighborPosition = adj[position * stride + j];
                    if (neighborPosition < 0) {
                        break;
                    }
                    float score = scorer.score(level, neighborPosition);
                    if (score > currentScore) {
                        currentScore = score;
                        position = neighborPosition;
                        improved = true;
                    }
                }
            }
            current = nodes[level][position];
        }
        return current;
    }

    /**
     * Breadth-first walk over the level-1 graph, restarting at the lowest unvisited position
     * when a component is exhausted.
     *
     * @return walk position per level-1 position (one entry per level-1 node)
     */
    int[] walkPositions() {
        int n = nodes[1].length;
        int stride = degree[1];
        int[] adj = adjacency[1];
        int[] walkOf = new int[n];
        boolean[] seen = new boolean[n];
        int[] queue = new int[n];
        int head = 0, tail = 0, emitted = 0, nextUnseen = 0;
        while (emitted < n) {
            if (head == tail) {
                while (nextUnseen < n && seen[nextUnseen]) {
                    nextUnseen++;
                }
                if (nextUnseen >= n) {
                    break;
                }
                seen[nextUnseen] = true;
                queue[tail++] = nextUnseen;
            }
            int x = queue[head++];
            walkOf[x] = emitted++;
            for (int j = 0; j < stride; j++) {
                int y = adj[x * stride + j];
                if (y < 0) {
                    break;
                }
                if (!seen[y]) {
                    seen[y] = true;
                    queue[tail++] = y;
                }
            }
        }
        return walkOf;
    }

    /** Bytes of one row of the level-1 vector mapping. */
    int level1RowBytes() {
        return 4 * dimension;
    }

    /**
     * Maps {@code file}, the level-1 vectors by position in native byte order as the compactor
     * wrote them, read-only. The file is unlinked once mapped where the platform allows it (the mapping
     * keeps it alive); otherwise it is deleted on {@link #close()}.
     */
    void mapLevel1(Path file) throws IOException {
        int n = nodes[1].length;
        int rowBytes = level1RowBytes();
        level1ChunkRows = (int) Math.max(1, LEVEL1_CHUNK_BYTES / rowBytes);
        int chunkCount = n == 0 ? 0 : (n - 1) / level1ChunkRows + 1;
        level1Chunks = new MappedByteBuffer[chunkCount];
        level1Floats = new FloatBuffer[chunkCount];
        try (FileChannel fc = FileChannel.open(file, StandardOpenOption.READ)) {
            for (int c = 0; c < chunkCount; c++) {
                long from = (long) c * level1ChunkRows;
                long rows = Math.min(level1ChunkRows, n - from);
                level1Chunks[c] = fc.map(FileChannel.MapMode.READ_ONLY, from * rowBytes, rows * rowBytes);
                level1Floats[c] = level1Chunks[c].order(ByteOrder.nativeOrder()).asFloatBuffer();
            }
        }
        level1File = file;
        try {
            Files.delete(file);
            level1File = null;
        } catch (IOException e) {
            // a platform that refuses to unlink a mapped file: deleted on close
        }
    }

    private void releaseLevel1Mapping() {
        if (level1Chunks != null) {
            for (int i = 0; i < level1Chunks.length; i++) {
                if (level1Chunks[i] != null && UNSAFE != null) {
                    try {
                        UNSAFE.invokeCleaner(level1Chunks[i]);
                    } catch (RuntimeException | LinkageError e) {
                        log.warn("Could not unmap a hub-map chunk; it is released with the process", e);
                    }
                }
                level1Chunks[i] = null;
            }
            level1Floats = null;
        }
        if (level1File != null) {
            try {
                Files.delete(level1File);
            } catch (IOException e) {
                log.warn("Could not delete the hub-map vector file {}", level1File, e);
            }
            level1File = null;
        }
    }

    @Override
    public void close() {
        releaseLevel1Mapping();
    }

    /** Heap the map holds: the per-level node, adjacency and degree tables, the resident level vectors and norms. */
    long ramBytesUsed() {
        long size = RamUsageEstimator.shallowSizeOf(this) + OnDiskGraphIndexCompactor.sizeOfInts(degree)
                + OnDiskGraphIndexCompactor.sizeOfInts(nodes) + OnDiskGraphIndexCompactor.sizeOfInts(adjacency);
        for (VectorFloat<?> v : vectors) {
            if (v != null) size += v.ramBytesUsed();
        }
        if (norms != null) {
            for (float[] n : norms) {
                if (n != null) size += RamUsageEstimator.sizeOf(n);
            }
        }
        if (ash != null && ownsModel) size += ash.ramBytesUsed();
        if (codes != null) {
            for (var c : codes) {
                if (c != null) size += c.ramBytesUsed();
            }
        }
        return size;
    }
}
