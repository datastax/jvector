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

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.annotations.VisibleForTesting;
import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.graph.GraphIndex.NodeAtLevel;
import io.github.jbellis.jvector.graph.SearchResult.NodeScore;
import io.github.jbellis.jvector.graph.diversity.VamanaDiversityProvider;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.management.CompressionType;
import io.github.jbellis.jvector.management.GraphIndexBuilderConfig;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.BinaryQuantization;
import io.github.jbellis.jvector.quantization.BQVectors;
import io.github.jbellis.jvector.quantization.CompressedVectors;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.*;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.*;
import java.util.function.IntConsumer;
import java.util.function.Supplier;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentSkipListSet;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.IntStream;

import static io.github.jbellis.jvector.util.DocIdSetIterator.NO_MORE_DOCS;
import static java.lang.Math.*;

/**
 * Builder for Concurrent GraphIndex. See {@link GraphIndex} for a high level overview, and the
 * comments to `addGraphNode` for details on the concurrent building approach.
 * <p>
 * GIB allocates scratch space and copies of the RandomAccessVectorValues for each thread
 * that calls `addGraphNode`.  These allocations are retained until the GIB itself is no longer referenced.
 * Under most conditions this is not something you need to worry about, but it does mean
 * that spawning a new Thread per call is not advisable.  This includes virtual threads.
 */
public class GraphIndexBuilder implements Closeable, Accountable {
    private static final Logger logger = LoggerFactory.getLogger(GraphIndexBuilder.class);

    private final int beamWidth;
    private final ExplicitThreadLocal<NodeArray> naturalScratch;
    private final ExplicitThreadLocal<NodeArray> concurrentScratch;

    private final int dimension;
    private final float neighborOverflow;
    private final float alpha;
    private final boolean addHierarchy;
    private final boolean refineFinalGraph;
    // read once, so a management change cannot alter a build in progress
    private final boolean reconnectOrphans = GraphIndexBuilderConfig.getInstance().isReconnectOrphans();

    @VisibleForTesting
    final MutableGraphIndex graph;

    @VisibleForTesting
    boolean isRefineFinalGraph() {
        return refineFinalGraph;
    }

    private final ConcurrentSkipListSet<NodeAtLevel> insertionsInProgress = new ConcurrentSkipListSet<>();

    private final BuildScoreProvider scoreProvider;

    private final ForkJoinPool simdExecutor;
    private final ForkJoinPool parallelExecutor;

    private final ExplicitThreadLocal<GraphSearcher> searchers;
    /** Orphans whose repair searches run in parallel before their edges are added; small, so few miss each other. */
    private static final int REPAIR_BATCH = 256;
    /** Batches of fewer orphans are prepared on the calling thread: handing them to the pool costs more than it saves. */
    private static final int MIN_PARALLEL_BATCH = 16;
    /** Link choices per task when an orphan that searched again has its choices made in parallel. */
    private static final int CHOICE_CHUNK = 4;
    /** In a link choice's upper half: the node taking the edge has a free slot, so nothing is evicted. */
    private static final int FREE_SLOT = -2;
    /** Nodes per task when a walk frontier is expanded in parallel; smaller frontiers are expanded on the calling thread. */
    private static final int WALK_CHUNK = 256;

    private final Random rng;

    /**
     * Whether the orphan repair uses the link choices made alongside its parallel searches; tests turn this off to
     * check that the graph is the same when every choice is made as its edge is added.
     */
    boolean reuseLinkChoices = true;

    private static BuildScoreProvider getBuildScoreProvider(RandomAccessVectorValues vectorValues, VectorSimilarityFunction similarityFunction) {
        var config = GraphIndexBuilderConfig.getInstance();
        int pqSubspaces = vectorValues.dimension() / config.getPqMFactor();
        // ASH has no JMX settings of its own; it uses the builder's defaults.
        CompressedVectors compressed = compress(vectorValues, similarityFunction, resolveJmxBuildCompressionType(), pqSubspaces,
                                                config.isPqCenterData(), config.getPqAnisotropicThreshold(),
                                                vectorValues.dimension(), AsymmetricHashing.DEFAULT_BITS_PER_DIMENSION,
                                                PhysicalCoreExecutor.pool(), ForkJoinPool.commonPool());
        return buildScoreProvider(vectorValues, similarityFunction, compressed);
    }

    /**
     * Compresses {@code vectorValues} for building with compressed scores: trains the quantizer and
     * encodes every vector for {@code similarityFunction}, using the given executors. Product quantization ({@link CompressionType#PQ})
     * uses {@code pqSubspaces} subspaces, {@code pqGlobalCentering} and {@code pqAnisotropicThreshold},
     * and takes its cluster count from {@link GraphIndexBuilderConfig}. Asymmetric hashing
     * ({@link CompressionType#ASH}) projects to {@code ashProjectedDimensions} dimensions of
     * {@code ashBitsPerDimension} bits each, trained with ITQ around a single landmark, as ASH
     * construction scoring requires.
     *
     * @return the {@link PQVectors}, {@link BQVectors} or {@link ASHVectors}, or null for
     *         {@link CompressionType#NONE}
     * @throws IllegalArgumentException if {@code type} is not supported
     */
    static CompressedVectors compress(RandomAccessVectorValues vectorValues,
                                      VectorSimilarityFunction similarityFunction,
                                      CompressionType type,
                                      int pqSubspaces,
                                      boolean pqGlobalCentering,
                                      float pqAnisotropicThreshold,
                                      int ashProjectedDimensions,
                                      int ashBitsPerDimension,
                                      ForkJoinPool simdExecutor,
                                      ForkJoinPool parallelExecutor) {
        switch(type) {
            case NONE:
                return null;
            case PQ: {
                var config = GraphIndexBuilderConfig.getInstance();
                var compressor = ProductQuantization.compute(vectorValues, pqSubspaces, config.getPqK(),
                                                            pqGlobalCentering, pqAnisotropicThreshold,
                                                            simdExecutor, parallelExecutor);
                return compressor.encodeAll(vectorValues, simdExecutor);
            }
            case BQ:
                return BinaryQuantization.compute(vectorValues, parallelExecutor).encodeAll(vectorValues, simdExecutor);
            case ASH: {
                int encodedBits = AsymmetricHashing.HEADER_BITS + ashProjectedDimensions * ashBitsPerDimension;
                AsymmetricHashing ash;
                try {
                    ash = AsymmetricHashing.initialize(vectorValues, similarityFunction, AsymmetricHashing.ITQ, encodedBits, 1,
                                                 ashBitsPerDimension);
                } catch (IOException e) {
                    throw new UncheckedIOException(e);
                }
                return ash.encodeAll(vectorValues, simdExecutor);
            }
            default:
                throw new IllegalArgumentException("Unsupported build compression type: " + type);
        }
    }

    private static BuildScoreProvider getBuildScoreProvider(RandomAccessByteVectorValues vectorValues, ByteVectorSimilarityFunction similarityFunction) {
        // Byte vectors do not support PQ/BQ build-time compression; always use the direct provider.
        return BuildScoreProvider.byteVectorScoreProvider(vectorValues, similarityFunction);
    }

    /**
     * Returns a build score provider for {@code vectorValues}: exact comparisons when {@code compressed}
     * is null, otherwise comparisons of the compressed vectors from {@link #compress}.
     */
    static BuildScoreProvider buildScoreProvider(RandomAccessVectorValues vectorValues,
                                                 VectorSimilarityFunction similarityFunction,
                                                 CompressedVectors compressed) {
        if (compressed == null) {
            return BuildScoreProvider.randomAccessScoreProvider(vectorValues, similarityFunction);
        }
        if (compressed instanceof PQVectors) {
            return BuildScoreProvider.pqBuildScoreProvider(similarityFunction, (PQVectors) compressed);
        }
        if (compressed instanceof BQVectors) {
            return BuildScoreProvider.bqBuildScoreProvider(similarityFunction, (BQVectors) compressed);
        }
        if (compressed instanceof ASHVectors) {
            return BuildScoreProvider.ashBuildScoreProvider((ASHVectors) compressed);
        }
        throw new IllegalArgumentException("Unsupported compressed vectors: " + compressed.getClass().getName());
    }

    /**
     * Reads all the vectors from vector values, builds a graph connecting them by their dense
     * ordinals, using the given hyperparameter settings, and returns the resulting graph.
     * By default, refineFinalGraph = true.
     *
     * @param vectorValues     the vectors whose relations are represented by the graph - must provide a
     *                         different view over those vectors than the one used to add via addGraphNode.
     * @param M                – the maximum number of connections a node can have
     * @param beamWidth        the size of the beam search to use when finding nearest neighbors.
     * @param neighborOverflow the ratio of extra neighbors to allow temporarily when inserting a
     *                         node. larger values will build more efficiently, but use more memory.
     * @param alpha            how aggressive pruning diverse neighbors should be.  Set alpha &gt; 1.0 to
     *                         allow longer edges.  If alpha = 1.0 then the equivalent of the lowest level of
     *                         an HNSW graph will be created, which is usually not what you want.
     * @param addHierarchy     whether we want to add an HNSW-style hierarchy on top of the Vamana index.
     * @deprecated Use the equivalent constructor without {@code addHierarchy}; that value is now
     *             controlled via {@link io.github.jbellis.jvector.management.GraphIndexBuilderConfig}.
     */
    @Deprecated
    public GraphIndexBuilder(RandomAccessVectorValues vectorValues,
                             VectorSimilarityFunction similarityFunction,
                             int M,
                             int beamWidth,
                             float neighborOverflow,
                             float alpha,
                             boolean addHierarchy)
    {
        this(BuildScoreProvider.randomAccessScoreProvider(vectorValues, similarityFunction),
                vectorValues.dimension(),
                M,
                beamWidth,
                neighborOverflow,
                alpha,
                addHierarchy,
                true);
    }

    /**
     * Reads all the vectors from vector values, builds a graph connecting them by their dense
     * ordinals, using the given hyperparameter settings, and returns the resulting graph.
     *
     * @param vectorValues     the vectors whose relations are represented by the graph - must provide a
     *                         different view over those vectors than the one used to add via addGraphNode.
     * @param M                – the maximum number of connections a node can have
     * @param beamWidth        the size of the beam search to use when finding nearest neighbors.
     * @param neighborOverflow the ratio of extra neighbors to allow temporarily when inserting a
     *                         node. larger values will build more efficiently, but use more memory.
     * @param alpha            how aggressive pruning diverse neighbors should be.  Set alpha &gt; 1.0 to
     *                         allow longer edges.  If alpha = 1.0 then the equivalent of the lowest level of
     *                         an HNSW graph will be created, which is usually not what you want.
     * @param addHierarchy     whether we want to add an HNSW-style hierarchy on top of the Vamana index.
     * @param refineFinalGraph whether we do a second pass over each node in the graph to refine its connections
     * @deprecated Use the equivalent constructor without {@code addHierarchy} and {@code refineFinalGraph};
     *             those values are now controlled via {@link io.github.jbellis.jvector.management.GraphIndexBuilderConfig}.
     */
    @Deprecated
    public GraphIndexBuilder(RandomAccessVectorValues vectorValues,
                             VectorSimilarityFunction similarityFunction,
                             int M,
                             int beamWidth,
                             float neighborOverflow,
                             float alpha,
                             boolean addHierarchy,
                             boolean refineFinalGraph)
    {
        this(BuildScoreProvider.randomAccessScoreProvider(vectorValues, similarityFunction),
                vectorValues.dimension(),
                M,
                beamWidth,
                neighborOverflow,
                alpha,
                addHierarchy,
                refineFinalGraph);
    }

    /**
     * Reads all the vectors from vector values, builds a graph connecting them by their dense
     * ordinals, using the given hyperparameter settings, and returns the resulting graph.
     * Default executor pools are used.
     * By default, refineFinalGraph = true.
     *
     * @param scoreProvider    describes how to determine the similarities between vectors
     * @param M                the maximum number of connections a node can have
     * @param beamWidth        the size of the beam search to use when finding nearest neighbors.
     * @param neighborOverflow the ratio of extra neighbors to allow temporarily when inserting a
     *                         node. larger values will build more efficiently, but use more memory.
     * @param alpha            how aggressive pruning diverse neighbors should be.  Set alpha &gt; 1.0 to
     *                         allow longer edges.  If alpha = 1.0 then the equivalent of the lowest level of
     *                         an HNSW graph will be created, which is usually not what you want.
     * @param addHierarchy     whether we want to add an HNSW-style hierarchy on top of the Vamana index.
     * @deprecated Use the equivalent constructor without {@code addHierarchy}; that value is now
     *             controlled via {@link io.github.jbellis.jvector.management.GraphIndexBuilderConfig}.
     */
    @Deprecated
    public GraphIndexBuilder(BuildScoreProvider scoreProvider,
                             int dimension,
                             int M,
                             int beamWidth,
                             float neighborOverflow,
                             float alpha,
                             boolean addHierarchy)
    {
        this(scoreProvider, dimension, M, beamWidth, neighborOverflow, alpha, addHierarchy, true, PhysicalCoreExecutor.pool(), ForkJoinPool.commonPool());
    }

    /**
     * Reads all the vectors from vector values, builds a graph connecting them by their dense
     * ordinals, using the given hyperparameter settings, and returns the resulting graph.
     * Default executor pools are used.
     *
     * @param scoreProvider    describes how to determine the similarities between vectors
     * @param M                the maximum number of connections a node can have
     * @param beamWidth        the size of the beam search to use when finding nearest neighbors.
     * @param neighborOverflow the ratio of extra neighbors to allow temporarily when inserting a
     *                         node. larger values will build more efficiently, but use more memory.
     * @param alpha            how aggressive pruning diverse neighbors should be.  Set alpha &gt; 1.0 to
     *                         allow longer edges.  If alpha = 1.0 then the equivalent of the lowest level of
     *                         an HNSW graph will be created, which is usually not what you want.
     * @param addHierarchy     whether we want to add an HNSW-style hierarchy on top of the Vamana index.
     * @param refineFinalGraph whether we do a second pass over each node in the graph to refine its connections
     * @deprecated Use the equivalent constructor without {@code addHierarchy} and {@code refineFinalGraph};
     *             those values are now controlled via {@link io.github.jbellis.jvector.management.GraphIndexBuilderConfig}.
     */
    @Deprecated
    public GraphIndexBuilder(BuildScoreProvider scoreProvider,
                             int dimension,
                             int M,
                             int beamWidth,
                             float neighborOverflow,
                             float alpha,
                             boolean addHierarchy,
                             boolean refineFinalGraph)
    {
        this(scoreProvider, dimension, M, beamWidth, neighborOverflow, alpha, addHierarchy, refineFinalGraph, PhysicalCoreExecutor.pool(), ForkJoinPool.commonPool());
    }

    /**
     * Reads all the vectors from vector values, builds a graph connecting them by their dense
     * ordinals, using the given hyperparameter settings, and returns the resulting graph.
     *
     * @param scoreProvider    describes how to determine the similarities between vectors
     * @param M                the maximum number of connections a node can have
     * @param beamWidth        the size of the beam search to use when finding nearest neighbors.
     * @param neighborOverflow the ratio of extra neighbors to allow temporarily when inserting a
     *                         node. larger values will build more efficiently, but use more memory.
     * @param alpha            how aggressive pruning diverse neighbors should be.  Set alpha &gt; 1.0 to
     *                         allow longer edges.  If alpha = 1.0 then the equivalent of the lowest level of
     *                         an HNSW graph will be created, which is usually not what you want.
     * @param addHierarchy     whether we want to add an HNSW-style hierarchy on top of the Vamana index.
     * @param refineFinalGraph whether we do a second pass over each node in the graph to refine its connections
     * @param simdExecutor     ForkJoinPool instance for SIMD operations, best is to use a pool with the size of
     *                         the number of physical cores.
     * @param parallelExecutor ForkJoinPool instance for parallel stream operations
     * @deprecated Use the equivalent constructor without {@code addHierarchy} and {@code refineFinalGraph};
     *             those values are now controlled via {@link io.github.jbellis.jvector.management.GraphIndexBuilderConfig}.
     */
    @Deprecated
    public GraphIndexBuilder(BuildScoreProvider scoreProvider,
                             int dimension,
                             int M,
                             int beamWidth,
                             float neighborOverflow,
                             float alpha,
                             boolean addHierarchy,
                             boolean refineFinalGraph,
                             ForkJoinPool simdExecutor,
                             ForkJoinPool parallelExecutor)
    {
        this(scoreProvider, dimension, List.of(M), beamWidth, neighborOverflow, alpha, addHierarchy, refineFinalGraph, simdExecutor, parallelExecutor);
    }

    /**
     * Reads all the vectors from vector values, builds a graph connecting them by their dense
     * ordinals, using the given hyperparameter settings, and returns the resulting graph.
     * Default executor pools are used.
     *
     * @param scoreProvider    describes how to determine the similarities between vectors
     * @param maxDegrees       the maximum number of connections a node can have in each layer; if fewer entries
     *      *                  are specified than the number of layers, the last entry is used for all remaining layers.
     * @param beamWidth        the size of the beam search to use when finding nearest neighbors.
     * @param neighborOverflow the ratio of extra neighbors to allow temporarily when inserting a
     *                         node. larger values will build more efficiently, but use more memory.
     * @param alpha            how aggressive pruning diverse neighbors should be.  Set alpha &gt; 1.0 to
     *                         allow longer edges.  If alpha = 1.0 then the equivalent of the lowest level of
     *                         an HNSW graph will be created, which is usually not what you want.
     * @param addHierarchy     whether we want to add an HNSW-style hierarchy on top of the Vamana index.
     * @param refineFinalGraph whether we do a second pass over each node in the graph to refine its connections
     * @deprecated Use the equivalent constructor without {@code addHierarchy} and {@code refineFinalGraph};
     *             those values are now controlled via {@link io.github.jbellis.jvector.management.GraphIndexBuilderConfig}.
     */
    @Deprecated
    public GraphIndexBuilder(BuildScoreProvider scoreProvider,
                             int dimension,
                             List<Integer> maxDegrees,
                             int beamWidth,
                             float neighborOverflow,
                             float alpha,
                             boolean addHierarchy,
                             boolean refineFinalGraph)
    {
        this(scoreProvider, dimension, maxDegrees, beamWidth, neighborOverflow, alpha, addHierarchy, refineFinalGraph, PhysicalCoreExecutor.pool(), ForkJoinPool.commonPool());
    }

    /**
     * Reads all the vectors from vector values, builds a graph connecting them by their dense
     * ordinals, using the given hyperparameter settings, and returns the resulting graph.
     *
     * @param scoreProvider    describes how to determine the similarities between vectors
     * @param maxDegrees       the maximum number of connections a node can have in each layer; if fewer entries
     *                         are specified than the number of layers, the last entry is used for all remaining layers.
     * @param beamWidth        the size of the beam search to use when finding nearest neighbors.
     * @param neighborOverflow the ratio of extra neighbors to allow temporarily when inserting a
     *                         node. larger values will build more efficiently, but use more memory.
     * @param alpha            how aggressive pruning diverse neighbors should be.  Set alpha &gt; 1.0 to
     *                         allow longer edges.  If alpha = 1.0 then the equivalent of the lowest level of
     *                         an HNSW graph will be created, which is usually not what you want.
     * @param addHierarchy     whether we want to add an HNSW-style hierarchy on top of the Vamana index.
     * @param refineFinalGraph whether we do a second pass over each node in the graph to refine its connections
     * @param simdExecutor     ForkJoinPool instance for SIMD operations, best is to use a pool with the size of
     *                         the number of physical cores.
     * @param parallelExecutor ForkJoinPool instance for parallel stream operations
     * @deprecated Use the equivalent constructor without {@code addHierarchy} and {@code refineFinalGraph};
     *             those values are now controlled via {@link io.github.jbellis.jvector.management.GraphIndexBuilderConfig}.
     */
    @Deprecated
    public GraphIndexBuilder(BuildScoreProvider scoreProvider,
                             int dimension,
                             List<Integer> maxDegrees,
                             int beamWidth,
                             float neighborOverflow,
                             float alpha,
                             boolean addHierarchy,
                             boolean refineFinalGraph,
                             ForkJoinPool simdExecutor,
                             ForkJoinPool parallelExecutor)
    {
        this(scoreProvider, dimension, maxDegrees, beamWidth, neighborOverflow, alpha,
             logCallerAddHierarchy(addHierarchy),
             logCallerRefineFinalGraph(refineFinalGraph),
             simdExecutor, parallelExecutor, null);
    }

    /**
     * Entry point for the fluent builder. {@code addHierarchy}, {@code refineFinalGraph}, and the
     * build-time compression strategy are administrative concerns controlled via
     * {@link io.github.jbellis.jvector.management.GraphIndexBuilderConfig} and are not exposed here;
     * use one of the deprecated constructors if you need to pin those per-instance.
     *
     * @param scoreProvider describes how to determine the similarities between vectors
     * @param dimension     the dimension of the vectors
     * @param maxDegrees    the maximum number of connections a node can have in each layer; if fewer entries
     *                      are specified than the number of layers, the last entry is used for all remaining layers.
     */
    public static Builder builder(BuildScoreProvider scoreProvider, int dimension, List<Integer> maxDegrees) {
        return new Builder(scoreProvider, dimension, maxDegrees);
    }

    /**
     * Entry point for the fluent builder, for the common case of a single (non-hierarchical) max degree.
     *
     * @param scoreProvider describes how to determine the similarities between vectors
     * @param dimension     the dimension of the vectors
     * @param M             the maximum number of connections a node can have
     */
    public static Builder builder(BuildScoreProvider scoreProvider, int dimension, int M) {
        return new Builder(scoreProvider, dimension, List.of(M));
    }

    /**
     * Entry point for the fluent builder, resolving the {@link BuildScoreProvider} from raw vectors via
     * {@link #getBuildScoreProvider(RandomAccessVectorValues, VectorSimilarityFunction)}.
     *
     * @param vectorValues       the vectors whose relations are represented by the graph
     * @param similarityFunction the similarity function to score vectors with
     * @param maxDegrees         the maximum number of connections a node can have in each layer; if fewer entries
     *                           are specified than the number of layers, the last entry is used for all remaining layers.
     */
    public static Builder builder(RandomAccessVectorValues vectorValues, VectorSimilarityFunction similarityFunction, List<Integer> maxDegrees) {
        return new Builder(getBuildScoreProvider(vectorValues, similarityFunction), vectorValues.dimension(), maxDegrees);
    }

    /**
     * Entry point for the fluent builder, for the common case of a single (non-hierarchical) max degree,
     * resolving the {@link BuildScoreProvider} from raw vectors.
     *
     * @param vectorValues       the vectors whose relations are represented by the graph
     * @param similarityFunction the similarity function to score vectors with
     * @param M                  the maximum number of connections a node can have
     */
    public static Builder builder(RandomAccessVectorValues vectorValues, VectorSimilarityFunction similarityFunction, int M) {
        return builder(vectorValues, similarityFunction, List.of(M));
    }

    /**
     * Entry point for the fluent builder for int8 byte vectors, resolving the {@link BuildScoreProvider}
     * from raw byte vectors via {@link BuildScoreProvider#byteVectorScoreProvider}.
     *
     * @param vectorValues       the int8 byte vectors whose relations are represented by the graph
     * @param similarityFunction the byte-vector similarity function to score vectors with
     * @param maxDegrees         the maximum number of connections a node can have in each layer; if fewer entries
     *                           are specified than the number of layers, the last entry is used for all remaining layers.
     */
    public static Builder builder(RandomAccessByteVectorValues vectorValues, ByteVectorSimilarityFunction similarityFunction, List<Integer> maxDegrees) {
        return new Builder(getBuildScoreProvider(vectorValues, similarityFunction), vectorValues.dimension(), maxDegrees);
    }

    /**
     * Entry point for the fluent builder for int8 byte vectors, for the common case of a single
     * (non-hierarchical) max degree.
     *
     * @param vectorValues       the int8 byte vectors whose relations are represented by the graph
     * @param similarityFunction the byte-vector similarity function to score vectors with
     * @param M                  the maximum number of connections a node can have
     */
    public static Builder builder(RandomAccessByteVectorValues vectorValues, ByteVectorSimilarityFunction similarityFunction, int M) {
        return builder(vectorValues, similarityFunction, List.of(M));
    }

    /**
     * Entry point for the fluent builder, building from an existing {@link MutableGraphIndex} (e.g. one just
     * loaded from disk) rather than constructing a fresh {@link OnHeapGraphIndex}. {@code addHierarchy} is not
     * settable here — it is structural and is always derived from {@code mutableGraphIndex}'s own topology.
     *
     * @param buildScoreProvider the provider responsible for calculating build scores.
     * @param dimension          the dimension of the vectors.
     * @param mutableGraphIndex  a mutable graph index to take ownership of and continue building on.
     */
    public static Builder builder(BuildScoreProvider buildScoreProvider, int dimension, MutableGraphIndex mutableGraphIndex) {
        return new Builder(buildScoreProvider, dimension, mutableGraphIndex);
    }

    /**
     * Fluent builder for {@link GraphIndexBuilder}. Collects the mutable configuration state itself;
     * {@code GraphIndexBuilder}'s own fields remain {@code final} and are set exactly once, in
     * {@link #build()}, via the private all-args constructors.
     * <p>
     * {@code beamWidth}, {@code neighborOverflow}, and {@code alpha} are required — if left unset,
     * {@link #build()} fails with the same {@link IllegalArgumentException} the constructors throw.
     */
    public static class Builder {
        private final BuildScoreProvider scoreProvider;
        private final int dimension;
        private final List<Integer> maxDegrees;
        private final MutableGraphIndex existingGraph;
        private int beamWidth;
        private float neighborOverflow;
        private float alpha;
        private ForkJoinPool simdExecutor = PhysicalCoreExecutor.pool();
        private ForkJoinPool parallelExecutor = ForkJoinPool.commonPool();

        private Builder(BuildScoreProvider scoreProvider, int dimension, List<Integer> maxDegrees) {
            this.scoreProvider = scoreProvider;
            this.dimension = dimension;
            this.maxDegrees = maxDegrees;
            this.existingGraph = null;
        }

        private Builder(BuildScoreProvider scoreProvider, int dimension, MutableGraphIndex existingGraph) {
            this.scoreProvider = scoreProvider;
            this.dimension = dimension;
            this.maxDegrees = null;
            this.existingGraph = existingGraph;
        }

        /** The size of the beam search to use when finding nearest neighbors. */
        public Builder withBeamWidth(int beamWidth) {
            this.beamWidth = beamWidth;
            return this;
        }

        /** The ratio of extra neighbors to allow temporarily when inserting a node. */
        public Builder withNeighborOverflow(float neighborOverflow) {
            this.neighborOverflow = neighborOverflow;
            return this;
        }

        /** How aggressive pruning diverse neighbors should be; alpha &gt; 1.0 allows longer edges. */
        public Builder withAlpha(float alpha) {
            this.alpha = alpha;
            return this;
        }

        /** ForkJoinPool for SIMD operations; ideally sized to the number of physical cores. Defaults to {@link PhysicalCoreExecutor#pool()}. */
        public Builder withSimdExecutor(ForkJoinPool simdExecutor) {
            this.simdExecutor = simdExecutor;
            return this;
        }

        /** ForkJoinPool for general parallel stream operations. Defaults to {@link ForkJoinPool#commonPool()}. */
        public Builder withParallelExecutor(ForkJoinPool parallelExecutor) {
            this.parallelExecutor = parallelExecutor;
            return this;
        }

        public GraphIndexBuilder build() {
            if (existingGraph != null) {
                boolean refineFinalGraph = resolveJmxRefineFinalGraph();
                return new GraphIndexBuilder(scoreProvider, dimension, existingGraph, beamWidth, neighborOverflow, alpha,
                                              refineFinalGraph, simdExecutor, parallelExecutor, null);
            }
            boolean addHierarchy = resolveJmxAddHierarchy(maxDegrees);
            boolean refineFinalGraph = resolveJmxRefineFinalGraph();
            return new GraphIndexBuilder(scoreProvider, dimension, maxDegrees, beamWidth, neighborOverflow, alpha,
                                          addHierarchy, refineFinalGraph, simdExecutor, parallelExecutor, null);
        }
    }

    // Workhorse — all public constructors funnel here. Package-private rather than private because
    // HnswIndexBuilder calls it directly.
    GraphIndexBuilder(BuildScoreProvider scoreProvider,
                              int dimension,
                              List<Integer> maxDegrees,
                              int beamWidth,
                              float neighborOverflow,
                              float alpha,
                              boolean addHierarchy,
                              boolean refineFinalGraph,
                              ForkJoinPool simdExecutor,
                              ForkJoinPool parallelExecutor,
                              @SuppressWarnings("unused") Void disambiguator) {
        if (maxDegrees.stream().anyMatch(i -> i <= 0)) {
            throw new IllegalArgumentException("layer degrees must be positive");
        }
        if (maxDegrees.size() > 1 && !addHierarchy) {
            throw new IllegalArgumentException("Cannot specify multiple max degrees with addHierarchy=False");
        }
        if (beamWidth <= 0) {
            throw new IllegalArgumentException("beamWidth must be positive");
        }
        if (neighborOverflow < 1.0f) {
            throw new IllegalArgumentException("neighborOverflow must be >= 1.0");
        }
        if (alpha <= 0) {
            throw new IllegalArgumentException("alpha must be positive");
        }

        this.addHierarchy = addHierarchy;
        this.refineFinalGraph = refineFinalGraph;
        this.scoreProvider = scoreProvider;
        this.dimension = dimension;
        this.neighborOverflow = neighborOverflow;
        this.alpha = alpha;
        this.beamWidth = beamWidth;
        this.simdExecutor = simdExecutor;
        this.parallelExecutor = parallelExecutor;

        this.graph = new OnHeapGraphIndex(maxDegrees, dimension, neighborOverflow, new VamanaDiversityProvider(scoreProvider, alpha), addHierarchy,
                scoreProvider.similarityFunction(), scoreProvider.byteSimilarityFunction());

        this.searchers = ExplicitThreadLocal.withInitial(() -> {
            var gs = new GraphSearcher(graph);
            gs.usePruning(false);
            // Construction keeps adaptive stopping where the build provider asks for it, as ASH's does; the other
            // build providers name no similarity function, so their searches keep the standard rule.
            gs.useAdaptiveTermination(true);
            return gs;
        });

        // in scratch we store candidates in reverse order: worse candidates are first
        this.naturalScratch = ExplicitThreadLocal.withInitial(() -> new NodeArray(max(beamWidth, graph.maxDegree() + 1)));
        this.concurrentScratch = ExplicitThreadLocal.withInitial(() -> new NodeArray(max(beamWidth, graph.maxDegree() + 1)));

        this.rng = new Random(0);
    }

    // ── Source-logging helpers ────────────────────────────────────────────────
    // These are evaluated as arguments before this() fires, allowing us to log
    // the value source before the constructor body runs.

    private static boolean resolveJmxAddHierarchy(List<Integer> maxDegrees) {
        // if multiple degrees are specified, hierarchy is structurally required
        boolean v = maxDegrees.size() > 1 || GraphIndexBuilderConfig.getInstance().isAddHierarchy();
        logger.debug("addHierarchy={} (from GraphIndexBuilderConfig)", v);
        return v;
    }

    private static boolean resolveJmxRefineFinalGraph() {
        boolean v = GraphIndexBuilderConfig.getInstance().isRefineFinalGraph();
        logger.debug("refineFinalGraph={} (from GraphIndexBuilderConfig)", v);
        return v;
    }

    private static CompressionType resolveJmxBuildCompressionType() {
        String v = GraphIndexBuilderConfig.getInstance().getBuildCompressionType();
        logger.debug("buildCompressionType={} (from GraphIndexBuilderConfig)", v);
        return CompressionType.valueOf(v);
    }

    private static boolean logCallerAddHierarchy(boolean v) {
        logger.debug("addHierarchy={} (caller-provided via deprecated constructor)", v);
        return v;
    }

    private static boolean logCallerRefineFinalGraph(boolean v) {
        logger.debug("refineFinalGraph={} (caller-provided via deprecated constructor)", v);
        return v;
    }

    /**
     * Create this builder from an existing {@link io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex}, this is useful when we just loaded a graph from disk
     * copy it into {@link OnHeapGraphIndex} and then start mutating it with minimal overhead of recreating the mutable {@link OnHeapGraphIndex} used in the new GraphIndexBuilder object
     *
     * @param buildScoreProvider the provider responsible for calculating build scores.
     * @param mutableGraphIndex a mutable graph index.
     * @param beamWidth the width of the beam used during the graph building process.
     * @param neighborOverflow the factor determining how many additional neighbors are allowed beyond the configured limit.
     * @param alpha the weight factor for balancing score computations.
     * @param refineFinalGraph whether to perform a refinement step on the final graph structure.
     * @param simdExecutor the ForkJoinPool executor used for SIMD tasks during graph building.
     * @param parallelExecutor the ForkJoinPool executor used for general parallelization during graph building.
     * @deprecated Use the equivalent constructor without {@code refineFinalGraph}; that value is now
     *             controlled via {@link io.github.jbellis.jvector.management.GraphIndexBuilderConfig}.
     */
    @Deprecated
    @Experimental
    public GraphIndexBuilder(BuildScoreProvider buildScoreProvider, int dimension, MutableGraphIndex mutableGraphIndex, int beamWidth, float neighborOverflow, float alpha, boolean refineFinalGraph, ForkJoinPool simdExecutor, ForkJoinPool parallelExecutor) {
        this(buildScoreProvider, dimension, mutableGraphIndex, beamWidth, neighborOverflow, alpha,
             logCallerRefineFinalGraph(refineFinalGraph), simdExecutor, parallelExecutor,
             null);
    }

    // mutableGraphIndex workhorse — addHierarchy is always derived from the existing graph. Package-private
    // rather than private because HnswIndexBuilder calls it directly.
    GraphIndexBuilder(BuildScoreProvider buildScoreProvider, int dimension, MutableGraphIndex mutableGraphIndex, int beamWidth, float neighborOverflow, float alpha, boolean refineFinalGraph, ForkJoinPool simdExecutor, ForkJoinPool parallelExecutor, @SuppressWarnings("unused") Void disambiguator) {
        if (beamWidth <= 0) {
            throw new IllegalArgumentException("beamWidth must be positive");
        }
        if (neighborOverflow < 1.0f) {
            throw new IllegalArgumentException("neighborOverflow must be >= 1.0");
        }
        if (alpha <= 0) {
            throw new IllegalArgumentException("alpha must be positive");
        }

        this.scoreProvider = buildScoreProvider;
        this.neighborOverflow = neighborOverflow;
        this.dimension = dimension;
        this.alpha = alpha;
        // addHierarchy is structural — it must match the existing graph's topology
        this.addHierarchy = mutableGraphIndex.isHierarchical();
        this.refineFinalGraph = refineFinalGraph;
        this.beamWidth = beamWidth;
        this.simdExecutor = simdExecutor;
        this.parallelExecutor = parallelExecutor;

        this.graph = mutableGraphIndex;

        this.searchers = ExplicitThreadLocal.withInitial(() -> {
            var gs = new GraphSearcher(graph);
            gs.usePruning(false);
            // Construction keeps adaptive stopping where the build provider asks for it, as ASH's does; the other
            // build providers name no similarity function, so their searches keep the standard rule.
            gs.useAdaptiveTermination(true);
            return gs;
        });

        // in scratch, we store candidates in reverse order: worse candidates are first
        this.naturalScratch = ExplicitThreadLocal.withInitial(() -> new NodeArray(max(beamWidth, graph.maxDegree() + 1)));
        this.concurrentScratch = ExplicitThreadLocal.withInitial(() -> new NodeArray(max(beamWidth, graph.maxDegree() + 1)));

        this.rng = new Random(0);
    }

    // used by Cassandra when it fine-tunes the PQ codebook
    public static GraphIndexBuilder rescore(GraphIndexBuilder other, BuildScoreProvider newProvider) {
        var newBuilder = new GraphIndexBuilder(newProvider,
                other.dimension,
                other.graph.maxDegrees(),
                other.beamWidth,
                other.neighborOverflow,
                other.alpha,
                other.addHierarchy,
                other.refineFinalGraph,
                other.simdExecutor,
                other.parallelExecutor,
                null);

        var otherView = other.graph.getView();

        // Copy each node and its neighbors from the old graph to the new one
        other.parallelExecutor.submit(() -> {
            IntStream.range(0, other.graph.getIdUpperBound()).parallel().forEach(i -> {
                // Find the highest layer this node exists in
                int maxLayer = other.graph.getMaxLevelForNode(i);
                if (maxLayer < 0) {
                    return;
                }

                // Loop over 0..maxLayer, re-score neighbors for each layer
                var sf = newProvider.searchProviderFor(i).scoreFunction();
                for (int lvl = 0; lvl <= maxLayer; lvl++) {
                    var oldNeighborsIt = otherView.getNeighborsIterator(lvl, i);
                    // Copy edges, compute new scores
                    var newNeighbors = new NodeArray(oldNeighborsIt.size());
                    while (oldNeighborsIt.hasNext()) {
                        int neighbor = oldNeighborsIt.nextInt();
                        // since we're using a different score provider, use insertSorted instead of addInOrder
                        newNeighbors.insertSorted(neighbor, sf.similarityTo(neighbor));
                    }
                    newBuilder.graph.connectNode(lvl, i, newNeighbors);
                }
                sf.release();

                // connectNode alone leaves the node's completion time at its CompletionTracker
                // default (Integer.MAX_VALUE), which makes ConcurrentGraphIndexView.getNeighborsIterator
                // hide it from every subsequent concurrent view taken on newBuilder.graph. Mark it complete now,
                // so any view afterward sees the whole copied graph again.
                newBuilder.graph.markComplete(new NodeAtLevel(maxLayer, i));

                // Carry over a pending delete: the node is copied like any other so its edges survive
                // until cleanup() removes it, but it must stay hidden from searches and still be removed.
                if (other.graph.getDeletedNodes().get(i)) {
                    newBuilder.graph.markDeleted(i);
                }
            });
        }).join();

        // Set the entry node
        newBuilder.graph.updateEntryNode(otherView.entryNode());

        return newBuilder;
    }

    /**
     * Adds every vector in {@code ravv} to the graph in parallel, at ordinals {@code 0} through
     * {@code ravv.size() - 1}, then calls {@link #cleanup()}. Equivalent to {@link #build(VectorValues)};
     * retained for binary compatibility with callers compiled against the float-only signature.
     *
     * @return the graph built by this builder
     */
    public PersistableGraphIndex build(RandomAccessVectorValues ravv) {
        return build((VectorValues<?>) ravv);
    }


    /**
     * Builds the graph from any {@link VectorValues} source — works for both
     * {@link RandomAccessVectorValues} (float32) and {@link RandomAccessByteVectorValues} (int8).
     * The score provider supplied at construction time determines how vectors are compared.
     */
    public PersistableGraphIndex build(VectorValues<?> ravv) {
        // Read the supplied vectors through per-thread views rather than assuming the score provider's match.
        if (ravv instanceof RandomAccessVectorValues) {
            addGraphNodesInParallel(simdExecutor, this, (RandomAccessVectorValues) ravv, 0, ravv.size());
        } else if (ravv instanceof RandomAccessByteVectorValues) {
            addGraphNodesInParallel(simdExecutor, this, (RandomAccessByteVectorValues) ravv, 0, ravv.size());
        } else {
            throw new IllegalArgumentException("Unsupported VectorValues type: " + ravv.getClass().getName());
        }
        cleanup();
        return graph;
    }

    /**
     * Adds nodes [start, end) in parallel using thread-local copies of ravv, then closes those copies.
     * The copies are closed only after every worker has stopped using them, even if a worker throws
     * and join() returns while sibling tasks are still running.
     */
    private static void addGraphNodesInParallel(ForkJoinPool executor, GraphIndexBuilder builder,
                                                RandomAccessVectorValues ravv, int start, int end) {
        var vv = ravv.threadLocalSupplier();
        addGraphNodesInParallel(executor, vv, start, end, node -> builder.addGraphNode(node, vv.get().getVector(node)));
    }

    /** As above, for int8 sources. */
    private static void addGraphNodesInParallel(ForkJoinPool executor, GraphIndexBuilder builder,
                                                RandomAccessByteVectorValues ravv, int start, int end) {
        var vv = ravv.threadLocalSupplier();
        addGraphNodesInParallel(executor, vv, start, end, node -> builder.addGraphNode(node, vv.get().getVector(node)));
    }

    private static void addGraphNodesInParallel(ForkJoinPool executor, Supplier<?> vv, int start, int end,
                                                IntConsumer addNode) {
        var workers = new ActiveWorkers();
        Throwable failure = null;
        try {
            executor.submit(() -> IntStream.range(start, end).parallel().forEach(node -> {
                if (!workers.enter()) {
                    return;
                }
                try {
                    addNode.accept(node);
                } finally {
                    workers.exit();
                }
            })).join();
        } catch (Throwable t) {
            failure = t;
            throw t;
        } finally {
            workers.stopAndAwait();
            closeThreadLocalSupplier(vv, failure);
        }
    }

    private static void closeThreadLocalSupplier(Supplier<?> supplier, Throwable failure) {
        if (!(supplier instanceof AutoCloseable)) {
            return;
        }
        try {
            ((AutoCloseable) supplier).close();
        } catch (Exception | Error e) {
            if (failure != null) {
                if (failure != e) {
                    failure.addSuppressed(e);
                }
            } else if (e instanceof Error) {
                throw (Error) e;
            } else if (e instanceof RuntimeException) {
                throw (RuntimeException) e;
            } else {
                throw new RuntimeException(e);
            }
        }
    }

    /**
     * Counts workers inside the parallel loop so cleanup can wait for them. Once stopped, workers
     * that have not started yet skip their node instead of touching resources about to be closed.
     */
    private static final class ActiveWorkers {
        private int active;
        private boolean stopped;

        synchronized boolean enter() {
            if (stopped) {
                return false;
            }
            active++;
            return true;
        }

        synchronized void exit() {
            if (--active == 0) {
                notifyAll();
            }
        }

        synchronized void stopAndAwait() {
            stopped = true;
            boolean interrupted = false;
            while (active > 0) {
                try {
                    wait();
                } catch (InterruptedException e) {
                    interrupted = true;
                }
            }
            if (interrupted) {
                Thread.currentThread().interrupt();
            }
        }
    }

    /**
     * Validates that the current entry node has been completely added.
     */
    void validateEntryNode() {
        if (graph.size(0) == 0) {
            return;
        }
        NodeAtLevel entry = graph.entryNode();
        if (entry == null || !graph.getView().contains(entry.level, entry.node)) {
            throw new IllegalStateException("Entry node was incompletely added! " + entry);
        }
    }

    /**
     * Cleanup the graph by completing removal of marked-for-delete nodes, trimming
     * neighbor sets to the advertised degree, and updating the entry node.
     * <p>
     * Uses default threadpool to process nodes in parallel.  There is currently no way to restrict this to a single thread.
     * <p>
     * Must be called before writing to disk.
     * <p>
     * May be called multiple times, but should not be called during concurrent modifications to the graph.
     * Releases the score provider's build caches when done ({@link BuildScoreProvider#releaseBuildCaches()}).
     */
    public void cleanup() {
        try {
            cleanupGraph();
        } finally {
            scoreProvider.releaseBuildCaches();
        }
    }

    private void cleanupGraph() {
        if (graph.size(0) == 0) {
            return;
        }
        validateEntryNode(); // sanity check before we start

        // purge deleted nodes.
        // backlinks can cause neighbors to soft-overflow, so do this before neighbors cleanup
        removeDeletedNodes();

        if (graph.size(0) == 0) {
            // After removing all the deleted nodes, we might end up with an empty graph.
            // The calls below expect a valid entry node, but we do not have one right now.
            return;
        }

        if (refineFinalGraph && graph.getMaxLevel() > 0) {
            // improve connections on everything in L1 & L0.
            // It may be helpful for 2D use cases, but empirically it seems unnecessary for high-dimensional vectors.
            // It may bring a slight improvement in recall for small maximum degrees,
            // but it can be easily be compensated by using a slightly larger neighborOverflow.
            parallelExecutor.submit(() -> {
                graph.nodeStream(1).parallel().forEach(this::improveConnections);
            }).join();
        }

        // clean up overflowed neighbor lists
        parallelExecutor.submit(() -> {
            IntStream.range(0, graph.getIdUpperBound()).parallel().forEach(id -> {
                for (int level = 0; level <= graph.getMaxLevel(); level++) {
                    graph.enforceDegree(id);
                }
            });
        }).join();

        // pruning can drop the last in-edge of a node, leaving it unreachable from the entry node
        if (reconnectOrphans) {
            reconnectOrphans();
        }

        graph.setAllMutationsCompleted();
    }

    /**
     * Tree-Safe Orphan Reconnect: makes every node reachable from the entry node in every layer.
     * <p>
     * One walk from the entry node marks the reachable nodes and records the edge each was first reached through
     * (its parent). Each node left unmarked is reinserted: the marked nodes it already links to each get an edge to
     * it, then a search for its vector, which can only visit marked nodes, finds the neighborhood later searches for it
     * will reach, and the diverse members of that neighborhood each get an edge to it, as an insertion's backlinks
     * would. The node also gets edges back to the marked nodes that linked to it, as an insertion's own neighbors
     * would, so a search that enters its group can also leave it. The walk then resumes from it, which marks its
     * whole unreached group. A full marked node makes room by dropping its worst edge that is not a parent edge, so
     * every marked node keeps its path from the entry node and no repair can strand another node: one pass suffices.
     * The edges out of an unmarked node are not on any marked node's path, so they may change freely.
     */
    private void reconnectOrphans() {
        int upper = graph.getIdUpperBound();
        var visited = new AtomicFixedBitSet(upper);
        var saturated = new FixedBitSet(upper); // nodes whose lists hold only tree edges, per layer
        var linked = new FixedBitSet(upper); // nodes that took an edge so far in a batch
        int[] parent = new int[upper]; // reused per layer: read only for nodes claimed in the same layer
        var diversity = new VamanaDiversityProvider(scoreProvider, alpha);
        var farther = new Farther(graph.maxDegree()); // eviction candidates, reused by every link in this repair
        // top down, so each repair search descends through layers already repaired
        for (int level = graph.getMaxLevel(); level >= 0; level--) {
            reconnectOrphans(level, visited, saturated, linked, parent, diversity, farther);
            visited.clear();
            saturated.clear();
        }
    }

    /** Makes every node of {@code level} reachable from the entry node in that layer. */
    private void reconnectOrphans(int level, AtomicFixedBitSet visited, FixedBitSet saturated, FixedBitSet linked,
                                  int[] parent, VamanaDiversityProvider diversity, Farther farther) {
        int entry = graph.entryNode().node;
        parent[entry] = -1; // the array may hold another node's id, a valid ordinal
        visited.set(entry);
        walk(level, entry, visited, parent);

        int[] orphans = new int[16];
        int count = 0;
        for (var nodes = graph.getNodes(level); nodes.hasNext(); ) {
            int node = nodes.nextInt();
            if (!visited.get(node)) {
                if (count == orphans.length) {
                    orphans = Arrays.copyOf(orphans, 2 * count);
                }
                orphans[count++] = node;
            }
        }
        if (count == 0) {
            return;
        }

        // The searches, diversity selections and eviction choices only read the graph, so each batch runs them in
        // parallel against the nodes marked before it; the edges are then added one orphan at a time, as tree safety
        // requires. A candidate stays marked and keeps its tree edges, and each edge is checked against the
        // candidate's list when added. Only a node that took an edge in the batch can lead a search to nodes marked
        // since, or lose an edge: an orphan whose results include one searches again, so nearby orphans find each
        // other (and do not all bridge from the same nodes) as they would one at a time, and a choice made for a node
        // that took an edge is made again when used.
        int reinserted = 0, unrepaired = 0, searchedAgain = 0;
        var candidates = new NodeArray[REPAIR_BATCH];
        var selected = new FixedBitSet[REPAIR_BATCH];
        var choices = new LinkChoices[REPAIR_BATCH];
        for (int start = 0; start < count; start += REPAIR_BATCH) {
            int[] batch = orphans;
            int from = start, n = Math.min(REPAIR_BATCH, count - start);
            IntConsumer prepare = i -> {
                int node = batch[from + i];
                if (visited.get(node)) {
                    candidates[i] = null; // reached through an orphan reinserted earlier
                } else {
                    candidates[i] = searchMarked(level, node, visited, saturated);
                    selected[i] = selectDiverse(level, candidates[i], diversity);
                    if (choices[i] == null) {
                        choices[i] = new LinkChoices(graph.maxDegree());
                    }
                    chooseEvictions(level, node, candidates[i], selected[i], visited, parent, choices[i], false, null);
                }
            };
            if (n < MIN_PARALLEL_BATCH) {
                for (int i = 0; i < n; i++) {
                    prepare.accept(i);
                }
            } else {
                parallelExecutor.submit(() -> IntStream.range(0, n).parallel().forEach(prepare)).join();
            }
            linked.clear();
            for (int i = 0; i < n; i++) {
                int node = batch[from + i];
                if (candidates[i] == null || visited.get(node)) {
                    continue; // reached through an orphan reinserted earlier in this batch
                }
                var found = candidates[i];
                var diverse = selected[i];
                if (anyMember(found, linked)) {
                    found = searchMarked(level, node, visited, saturated);
                    diverse = selectDiverse(level, found, diversity);
                    chooseEvictions(level, node, found, diverse, visited, parent, choices[i], true, farther);
                    searchedAgain++;
                }
                if (reinsertTreeSafe(level, node, found, diverse, visited, saturated, linked, parent, diversity,
                                     choices[i], farther)) {
                    reinserted++;
                    walk(level, node, visited, parent);
                } else {
                    unrepaired++;
                }
            }
        }
        logger.debug("Reinserted {} unreachable nodes in layer {} ({} searched again, {} left unreachable)",
                     reinserted, level, searchedAgain, unrepaired);
        if (unrepaired > 0) {
            logger.warn("{} nodes in layer {} are still unreachable from the entry node after reconnection", unrepaired, level);
        }
    }

    /** Marks every node reachable from {@code start} in {@code level} through unmarked nodes, recording parents. */
    private void walk(int level, int start, AtomicFixedBitSet visited, int[] parent) {
        int[] frontier = {start};
        int size = 1;
        while (size > 0) {
            // small frontiers (most resumed walks) are cheaper expanded here than handed to the pool;
            // wide levels are split into a few chunks per thread
            int chunks = size < WALK_CHUNK ? 1 : Math.min(4 * parallelExecutor.getParallelism(), (size + WALK_CHUNK - 1) / WALK_CHUNK);
            int[][] found = new int[chunks][];
            int[] current = frontier;
            int n = size;
            if (chunks == 1) {
                found[0] = expand(level, current, 0, n, visited, parent);
            } else {
                parallelExecutor.submit(() -> IntStream.range(0, chunks).parallel().forEach(c ->
                        found[c] = expand(level, current, (int) ((long) n * c / chunks), (int) ((long) n * (c + 1) / chunks),
                                          visited, parent))).join();
            }
            size = 0;
            for (int[] f : found) {
                size += f[0];
            }
            frontier = new int[size];
            int at = 0;
            for (int[] f : found) {
                System.arraycopy(f, 1, frontier, at, f[0]);
                at += f[0];
            }
        }
    }

    /**
     * Claims the unmarked neighbors in {@code level} of {@code frontier[from, to)}, recording their parents.
     *
     * @return the claimed nodes after a leading count: {@code {count, node, node, ...}}
     */
    private int[] expand(int level, int[] frontier, int from, int to, AtomicFixedBitSet visited, int[] parent) {
        int[] buffer = new int[1 + (to - from)];
        int count = 0;
        for (int i = from; i < to; i++) {
            int node = frontier[i];
            for (var it = graph.getNeighborsIterator(level, node); it.hasNext(); ) {
                int neighbor = it.nextInt();
                if (!visited.get(neighbor) && !visited.getAndSet(neighbor)) {
                    parent[neighbor] = node; // read only after the walk joins
                    if (count + 1 == buffer.length) {
                        buffer = Arrays.copyOf(buffer, 2 * buffer.length);
                    }
                    buffer[++count] = neighbor;
                }
            }
        }
        buffer[0] = count;
        return buffer;
    }

    /**
     * Gives the unmarked {@code node} edges in {@code level}, each added tree-safely: first from the marked nodes it
     * already links to, then from the diverse members ({@code selected}) of the neighborhood a search for it found
     * ({@code candidates}). The first node that takes an edge becomes its parent.
     *
     * @return false if no edge could be added
     */
    private boolean reinsertTreeSafe(int level, int node, NodeArray candidates, FixedBitSet selected,
                                     AtomicFixedBitSet visited, FixedBitSet saturated, FixedBitSet linked, int[] parent,
                                     VamanaDiversityProvider diversity, LinkChoices choices, Farther farther) {
        // The orphan's own out-neighbors were found with the vector it was inserted with, so they suit it even when a
        // search for its stored (possibly compressed) vector lands elsewhere. Until one takes an edge, each may evict.
        // A marked out-neighbor is also already a way back out of the orphan's group.
        int first = -1;
        boolean hasExit = false;
        for (var it = graph.getNeighborsIterator(level, node); it.hasNext(); ) {
            int neighbor = it.nextInt();
            if (!visited.get(neighbor)) {
                continue;
            }
            hasExit = true;
            float score = neighborScore(node, neighbor, choices);
            if (linkTreeSafe(level, neighbor, node, score, visited, parent, first < 0, linked, choices, farther)) {
                linked.set(neighbor);
                if (first < 0) {
                    first = neighbor;
                }
            }
        }
        // The search's neighborhood gets its own forced link, so the orphan is also reachable from the region a search
        // for it reaches, independent of its own neighbors.
        var takers = new NodeArray(4); // grows: every node that takes an edge here gets an exit back
        int fromSearch = linkCandidates(level, node, candidates, selected, visited, parent, linked, takers, choices,
                                        farther);
        if (first < 0) {
            first = fromSearch;
        }
        // Until the orphan has a link, a candidate refuses only if its list holds nothing but tree edges, as hubs can
        // once many orphans hang from them (unnormalized DOT_PRODUCT makes the largest vectors everyone's nearest).
        // Tree edges are never removed, so it stays full for the rest of this layer: mark it saturated, and search
        // again past every saturated node. Each round marks at least one more node, so it ends.
        while (first < 0 && candidates.size() > 0) {
            for (int i = 0; i < candidates.size(); i++) {
                saturated.set(candidates.getNode(i));
            }
            candidates = searchMarked(level, node, visited, saturated);
            first = linkCandidates(level, node, candidates, selectDiverse(level, candidates, diversity), visited,
                                   parent, linked, takers, choices, farther);
        }
        if (first < 0) {
            return false;
        }
        // Edges back to the region that now links to it, so a search that reaches the orphan's group can leave it;
        // without one, a group whose only ties to the rest point inward can hold a search that enters it. The first
        // may evict, unless the orphan already links to a marked node.
        for (int i = 0; i < takers.size(); i++) {
            if (addExit(level, node, takers.getNode(i), takers.getScore(i), !hasExit, farther)) {
                hasExit = true;
            }
        }
        parent[node] = first;
        visited.set(node);
        return true;
    }

    /** Whether any of {@code nodes} is in {@code set}. */
    private static boolean anyMember(NodeArray nodes, FixedBitSet set) {
        for (int i = 0; i < nodes.size(); i++) {
            if (set.get(nodes.getNode(i))) {
                return true;
            }
        }
        return false;
    }

    /** The diverse members of {@code candidates}, as an insertion would select its neighbors. */
    private FixedBitSet selectDiverse(int level, NodeArray candidates, VamanaDiversityProvider diversity) {
        var selected = new FixedBitSet(Math.max(1, candidates.size()));
        if (candidates.size() > 0) {
            diversity.retainDiverse(candidates, graph.getDegree(level), 0, selected);
        }
        return selected;
    }

    /**
     * Links {@code node} tree-safely from the {@code selected} candidates, then, if none took an edge, from any other
     * one, adding each that takes an edge to {@code linked} and {@code takers}. The first link may evict a non-tree edge whether or not
     * the orphan already has one.
     *
     * @return the first candidate that took an edge, or -1
     */
    private int linkCandidates(int level, int node, NodeArray candidates, FixedBitSet selected,
                               AtomicFixedBitSet visited, int[] parent, FixedBitSet linked, NodeArray takers,
                               LinkChoices choices, Farther farther) {
        int first = -1;
        for (int i = 0; i < candidates.size(); i++) {
            if (selected.get(i) && linkTreeSafe(level, candidates.getNode(i), node, candidates.getScore(i), visited,
                                                parent, first < 0, linked, choices, farther)) {
                linked.set(candidates.getNode(i));
                takers.insertSorted(candidates.getNode(i), candidates.getScore(i));
                if (first < 0) {
                    first = candidates.getNode(i);
                }
            }
        }
        // no diverse candidate could take an edge (small or fragmented graphs): any other search result
        for (int i = 0; first < 0 && i < candidates.size(); i++) {
            if (!selected.get(i) && linkTreeSafe(level, candidates.getNode(i), node, candidates.getScore(i), visited,
                                                 parent, true, linked, choices, farther)) {
                linked.set(candidates.getNode(i));
                takers.insertSorted(candidates.getNode(i), candidates.getScore(i));
                first = candidates.getNode(i);
            }
        }
        return first;
    }

    /**
     * Searches {@code level} for {@code node}'s own vector, descending the layers above it as insertion does, and
     * returns the marked nodes found that are not {@code excluded}, best first. The descent carries every node it
     * visits into the layer searched, the marked entry node among them, so a marked node is found unless excluded.
     */
    private NodeArray searchMarked(int level, int node, AtomicFixedBitSet visited, Bits excluded) {
        var ssp = scoreProvider.searchProviderFor(node);
        Bits marked = other -> other != node && visited.get(other) && (excluded == null || !excluded.get(other));
        try (var gs = searchers.get()) {
            gs.setView(graph.getView());
            gs.initializeInternal(ssp, graph.entryNode(), marked);
            var accepted = Bits.intersectionOf(marked, gs.getView().liveNodes());
            for (int lvl = graph.entryNode().level; lvl > level; lvl--) {
                gs.searchOneLayer(ssp, 1, Float.NEGATIVE_INFINITY, lvl, Bits.ALL);
                gs.setEntryPointsFromPreviousLayer();
            }
            // scores can be negative (DOT_PRODUCT on unnormalized vectors), so no threshold
            gs.searchOneLayer(ssp, beamWidth, Float.NEGATIVE_INFINITY, level, accepted);
            var candidates = new NodeArray(gs.approximateResults.size());
            gs.approximateResults.foreach(candidates::insertSorted);
            return candidates;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /**
     * Adds {@code from -> node} in {@code level} without removing a walk-tree edge: into a free slot, else in place
     * of the farthest non-tree neighbor that {@code node} makes redundant under the alpha rule, as diversity pruning
     * would. Only when {@code mustLink} (the node has no link yet) does it fall back to the farthest non-tree neighbor.
     * The choice comes from {@code choices} when it was made for {@code from} in this batch and {@code from} has
     * taken no edge since (it is not {@code linked}); otherwise it is made here. A stored choice is still the one made
     * here because, within a batch, a marked node's list changes only when it takes an edge in this method (an
     * orphan's exits change only the orphan's list), and a node's walk parent is written once, when the node is first
     * reached: so a marked node that has taken no edge keeps the list and tree children its choice was made from.
     * An assert checks the part that is cheap to check: a stored choice's edge is added.
     */
    private boolean linkTreeSafe(int level, int from, int node, float score, AtomicFixedBitSet visited, int[] parent,
                                 boolean mustLink, FixedBitSet linked, LinkChoices choices, Farther farther) {
        int c = !reuseLinkChoices || linked.get(from) ? -1 : choices.indexOf(from);
        long choice;
        if (c >= 0) {
            choice = choices.choices[c];
        } else if (linked.get(from) && links(level, from, node)) {
            return false; // took this node earlier in the same reinsertion: nothing to choose
        } else {
            choice = linkChoice(level, from, node, visited, parent, farther);
        }
        int evict = (int) (choice >> 32);
        if (evict == FREE_SLOT) {
            boolean added = graph.replaceEdge(level, from, -1, node, score);
            assert added || c < 0 : "a stored link choice is stale";
            return added;
        }
        if (evict < 0 && mustLink) {
            evict = (int) choice; // the fallback
        }
        if (evict < 0) {
            return false;
        }
        boolean added = graph.replaceEdge(level, from, evict, node, score);
        assert added || c < 0 : "a stored link choice is stale";
        return added;
    }

    /**
     * {@code node}'s diversity score to its marked out-neighbor: the score stored when its choices were made, if the
     * neighbor was marked then, else scored here (an entry made for a search result stores no score).
     */
    private float neighborScore(int node, int neighbor, LinkChoices choices) {
        int c = choices.indexOf(neighbor);
        if (c >= 0 && !Float.isNaN(choices.scores[c])) {
            return choices.scores[c];
        }
        return scoreProvider.diversityScoreFunctionFor(node).similarityTo(neighbor);
    }

    /** Whether {@code from} already has the edge {@code from -> node} in {@code level}. */
    private boolean links(int level, int from, int node) {
        for (var it = graph.getNeighborsIterator(level, from); it.hasNext(); ) {
            if (it.nextInt() == node) {
                return true;
            }
        }
        return false;
    }

    /**
     * How {@link #linkTreeSafe} would add {@code from -> node} in {@code level} given {@code from}'s list now: the
     * neighbor to evict for being redundant (or -1, or {@link #FREE_SLOT}) in the upper half, and the farthest
     * non-tree neighbor (or -1), the fallback when the node must link, in the lower half. Only reads the graph.
     * <p>
     * <b>Never hold two diversity score functions at once:</b> a build score provider may give each thread one function
     * and repoint it on the thread's next {@code diversityScoreFunctionFor} call (PQ build scores do), so a function
     * taken earlier would then score from the wrong node. {@code from}'s scores are therefore all taken first, and
     * {@code node}'s function only afterwards, in {@link #redundantFarthest}.
     */
    private long linkChoice(int level, int from, int node, AtomicFixedBitSet visited, int[] parent, Farther farther) {
        var it = graph.getNeighborsIterator(level, from);
        if (it.size() < graph.getDegree(level)) {
            return (long) FREE_SLOT << 32;
        }
        // compare in one score space: the diversity scores from "from", as pruning does
        var fromSf = scoreProvider.diversityScoreFunctionFor(from);
        float toNode = fromSf.similarityTo(node);
        int fallback = -1;
        float fallbackScore = Float.POSITIVE_INFINITY;
        farther.count = 0;
        while (it.hasNext()) {
            int neighbor = it.nextInt();
            if (visited.get(neighbor) && parent[neighbor] == from) {
                continue; // a walk-tree edge (parent[] is stale for unmarked nodes)
            }
            float s = fromSf.similarityTo(neighbor);
            if (s < fallbackScore) {
                fallback = neighbor;
                fallbackScore = s;
            }
            if (s < toNode) {
                farther.add(neighbor, s);
            }
        }
        return ((long) redundantFarthest(node, farther) << 32) | (fallback & 0xFFFFFFFFL);
    }

    /**
     * Makes, for the unmarked {@code node}, the link choices of its marked out-neighbors (with its scores to them) and
     * of its {@code selected} candidates. Choosing scores each full list against the node, most of a repair's work,
     * while adding the edges must run one orphan at a time, so the choices are made beforehand: alongside other
     * orphans' searches, or, for an orphan that searched {@code again}, for its new candidates only, split across the
     * pool when there are many. Its earlier choices stay: one for a node that has not taken an edge since is still
     * the choice linkTreeSafe would make, and one for a node that has is not used. {@code farther} is the calling
     * thread's scratch when searching {@code again} (the thread adding edges), and null on a pool thread.
     */
    private void chooseEvictions(int level, int node, NodeArray candidates, FixedBitSet selected,
                                 AtomicFixedBitSet visited, int[] parent, LinkChoices choices, boolean again,
                                 Farther farther) {
        if (!again) {
            choices.count = 0;
            // the node's scores first, then the other functions (see linkChoice: never hold two at once)
            var nodeSf = scoreProvider.diversityScoreFunctionFor(node);
            for (var it = graph.getNeighborsIterator(level, node); it.hasNext(); ) {
                int neighbor = it.nextInt();
                if (visited.get(neighbor)) {
                    choices.add(neighbor, nodeSf.similarityTo(neighbor));
                }
            }
        }
        int first = again ? choices.count : 0;
        for (int i = 0; i < candidates.size(); i++) {
            int candidate = candidates.getNode(i);
            if (selected.get(i) && choices.indexOf(candidate) < 0) {
                choices.add(candidate, Float.NaN);
            }
        }
        int count = choices.count;
        if (again && count - first >= MIN_PARALLEL_BATCH) {
            // a few targets per task, so each task allocates one scratch rather than one per target
            int chunks = (count - first + CHOICE_CHUNK - 1) / CHOICE_CHUNK;
            parallelExecutor.submit(() -> IntStream.range(0, chunks).parallel().forEach(k -> {
                var scratch = new Farther(graph.maxDegree());
                for (int c = first + k * CHOICE_CHUNK, end = Math.min(count, c + CHOICE_CHUNK); c < end; c++) {
                    choices.choices[c] = linkChoice(level, choices.targets[c], node, visited, parent, scratch);
                }
            })).join();
        } else if (first < count) {
            var scratch = farther != null ? farther : new Farther(graph.maxDegree());
            for (int c = first; c < count; c++) {
                choices.choices[c] = linkChoice(level, choices.targets[c], node, visited, parent, scratch);
            }
        }
    }

    /**
     * One orphan's link choices (see {@link #linkChoice}), made before its edges are added, with its scores to its
     * marked out-neighbors. Reused for the orphan in the same batch slot of each later batch in the layer.
     */
    private static final class LinkChoices {
        int[] targets;
        long[] choices;
        float[] scores;
        int count;

        LinkChoices(int capacity) {
            targets = new int[2 * capacity];
            choices = new long[2 * capacity];
            scores = new float[2 * capacity];
        }

        void add(int target, float score) {
            if (count == targets.length) {
                targets = Arrays.copyOf(targets, 2 * count);
                choices = Arrays.copyOf(choices, 2 * count);
                scores = Arrays.copyOf(scores, 2 * count);
            }
            targets[count] = target;
            scores[count++] = score;
        }

        int indexOf(int target) {
            for (int i = 0; i < count; i++) {
                if (targets[i] == target) {
                    return i;
                }
            }
            return -1;
        }
    }

    /**
     * Adds {@code node -> to} in {@code level} for the unmarked {@code node}: into a free slot, else in place of the
     * farthest neighbor that {@code to} makes redundant under the alpha rule, or, when {@code mustLink}, the farthest
     * neighbor. No marked node's path runs through an unmarked node's edges, so any of them may give way; a node it
     * drops that is still unmarked is reinserted later in the same pass.
     */
    private boolean addExit(int level, int node, int to, float score, boolean mustLink, Farther farther) {
        var it = graph.getNeighborsIterator(level, node);
        if (it.size() < graph.getDegree(level)) {
            return graph.replaceEdge(level, node, -1, to, score); // refuses an edge the node already has
        }
        // the node's scores first, then the other function (see linkTreeSafe: never hold two at once)
        var nodeSf = scoreProvider.diversityScoreFunctionFor(node);
        float toScore = nodeSf.similarityTo(to);
        int fallback = -1;
        float fallbackScore = Float.POSITIVE_INFINITY;
        farther.count = 0;
        while (it.hasNext()) {
            int neighbor = it.nextInt();
            float s = nodeSf.similarityTo(neighbor);
            if (s < fallbackScore) {
                fallback = neighbor;
                fallbackScore = s;
            }
            if (s < toScore) {
                farther.add(neighbor, s);
            }
        }
        int evict = redundantFarthest(to, farther);
        if (evict < 0 && mustLink) {
            evict = fallback;
        }
        // refused if the node already links to "to"
        return evict >= 0 && graph.replaceEdge(level, node, evict, to, score);
    }

    /**
     * The second pass of {@link #linkTreeSafe} and {@link #addExit}: of the list owner's neighbors in {@code farther}
     * (farther from it than {@code added}, with the owner's scores), the farthest that {@code added} makes redundant
     * under the alpha rule, or -1. The caller has finished with the owner's diversity score function, so taking
     * {@code added}'s here cannot repoint one still in use (see linkTreeSafe: never hold two at once).
     */
    private int redundantFarthest(int added, Farther farther) {
        if (farther.count == 0) {
            return -1;
        }
        var addedSf = scoreProvider.diversityScoreFunctionFor(added);
        int evict = -1;
        float evictScore = Float.POSITIVE_INFINITY;
        for (int i = 0; i < farther.count; i++) {
            float s = farther.scores[i];
            if (s < evictScore && addedSf.similarityTo(farther.nodes[i]) > VamanaDiversityProvider.diversityThreshold(s, alpha)) {
                evict = farther.nodes[i];
                evictScore = s;
            }
        }
        return evict;
    }

    /**
     * A list owner's neighbors that are farther from it than a node being added, with the owner's scores, kept between
     * the two passes of linkTreeSafe and addExit so that no two diversity score functions are in use at once. One
     * serves a whole repair, which adds edges on one thread; it starts at the largest degree and grows if ever needed.
     */
    private static final class Farther {
        int[] nodes;
        float[] scores;
        int count;

        Farther(int capacity) {
            nodes = new int[capacity];
            scores = new float[capacity];
        }

        void add(int node, float score) {
            if (count == nodes.length) {
                nodes = Arrays.copyOf(nodes, 2 * count + 1);
                scores = Arrays.copyOf(scores, 2 * count + 1);
            }
            nodes[count] = node;
            scores[count++] = score;
        }
    }

    private void improveConnections(int node) {
        var ssp = scoreProvider.searchProviderFor(node);
        var bits = new ExcludingBits(node);
        try (var gs = searchers.get()) {
            gs.initializeInternal(ssp, graph.entryNode(), bits);
            var acceptedBits = Bits.intersectionOf(bits, gs.getView().liveNodes());

            // Move downward from entry.level to 0
            for (int lvl = graph.entryNode().level; lvl >= 0; lvl--) {
                // This additional call seems redundant given that we have already initialized an ssp above.
                // However, there is a subtle interplay between the ssp of the search and the ssp used in insertDiverse.
                // Do not remove this line.
                ssp = scoreProvider.searchProviderFor(node);

                if (graph.getNeighborsIterator(lvl, node).size() > 0) {
                    // Threshold NEGATIVE_INFINITY, not 0.0f: only COSINE and EUCLIDEAN scores are bounded below by 0.
                    // DOT_PRODUCT scores are (1 + dot) / 2, which is negative for non-normalized vectors, and a 0.0f
                    // floor would discard every candidate of a node that is dissimilar to everything else.
                    gs.searchOneLayer(ssp, beamWidth, Float.NEGATIVE_INFINITY, lvl, acceptedBits);

                    var candidates = new NodeArray(gs.approximateResults.size());
                    gs.approximateResults.foreach(candidates::insertSorted);
                    graph.addEdges(lvl, node, candidates, neighborOverflow);
                } else {
                    gs.searchOneLayer(ssp, 1, Float.NEGATIVE_INFINITY, lvl, acceptedBits);
                }
                gs.setEntryPointsFromPreviousLayer();
                ssp.release(); // the searcher ends only the provider it was initialized with
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** Returns the graph this builder is building. It may still be under construction. */
    public PersistableGraphIndex getGraph() {
        return graph;
    }

    /**
     * Number of inserts in progress, across all threads.  Useful as a sanity check
     * when calling non-threadsafe methods like cleanup().  (Do not use it to try to
     * _prevent_ races, only to detect them.)
     */
    public int insertsInProgress() {
        return insertionsInProgress.size();
    }

    @Deprecated
    public long addGraphNode(int node, RandomAccessVectorValues ravv) {
        return addGraphNode(node, ravv.getVector(node));
    }

    /**
     * Assigns a hierarchy level to a node at random. It follows the HNSW sampling strategy.
     * @return The assigned level
     */
    private int getRandomGraphLevel() {
        double ml;
        double randDouble;
        if (addHierarchy) {
            ml = graph.getDegree(0) == 1 ? 1 : 1 / log(1.0 * graph.getDegree(0));
            do {
                randDouble = this.rng.nextDouble();  // avoid 0 value, as log(0) is undefined
            } while (randDouble == 0.0);
        } else {
            ml = 0;
            randDouble = 0;
        }
        return ((int) (-log(randDouble) * ml));
    }

    /**
     * Inserts a node with the given vector value to the graph.
     *
     * <p>To allow correctness under concurrency, we track in-progress updates in a
     * ConcurrentSkipListSet. After adding ourselves, we take a snapshot of this set, and consider all
     * other in-progress updates as neighbor candidates.
     *
     * @param node the node ID to add
     * @param vector the vector to add
     * @return an estimate of the number of extra bytes used by the graph after adding the given node
     */
    public long addGraphNode(int node, VectorFloat<?> vector) {
        var ssp = scoreProvider.searchProviderFor(vector);
        return addGraphNode(node, ssp);
    }

    /**
     * Inserts a node with the given int8 byte vector into the graph.
     *
     * @param node   the node ID to add
     * @param vector the byte vector to add
     * @return an estimate of the number of extra bytes used by the graph after adding the given node
     * @throws UnsupportedOperationException if this builder was not constructed with a byte-vector score provider
     * @throws IllegalArgumentException for a vector the similarity can't score, such as a zero vector under COSINE;
     *         the graph is unchanged
     */
    public long addGraphNode(int node, ByteSequence<?> vector) {
        var ssp = scoreProvider.searchProviderFor(vector);
        return addGraphNode(node, ssp);
    }

    /**
     * Inserts a node with the given vector value to the graph.
     *
     * <p>To allow correctness under concurrency, we track in-progress updates in a
     * ConcurrentSkipListSet. After adding ourselves, we take a snapshot of this set, and consider all
     * other in-progress updates as neighbor candidates.
     *
     * @param node the node ID to add
     * @param searchScoreProvider a SearchScoreProvider corresponding to the vector to add.
     *                            It needs to be compatible with the BuildScoreProvider provided to the constructor.
     *                            The insertion's search owns it: its score functions must not be used afterwards
     * @return an estimate of the number of extra bytes used by the graph after adding the given node
     */
    public long addGraphNode(int node, SearchScoreProvider searchScoreProvider) {
        var nodeLevel = new NodeAtLevel(getRandomGraphLevel(), node);
        // do this before adding to in-progress, so a concurrent writer checking
        // the in-progress set doesn't have to worry about uninitialized neighbor sets
        graph.addNode(nodeLevel);

        insertionsInProgress.add(nodeLevel);
        var inProgressBefore = insertionsInProgress.clone();
        try (var gs = searchers.get()) {
            var view = graph.getView();
            gs.setView(view); // new snapshot
            var naturalScratchPooled = naturalScratch.get();
            var concurrentScratchPooled = concurrentScratch.get();

            var bits = new ExcludingBits(nodeLevel.node);
            var entry = view.entryNode();
            SearchResult result;
            if (entry == null) {
                result = new SearchResult(new NodeScore[] {}, 0, 0, 0, 0, 0);
            } else {
                gs.initializeInternal(searchScoreProvider, entry, bits);

                // Move downward from entry.level to 1. Upper layers accept what layer 0 does, deleted nodes included,
                // as searches do: a deleted node stays in the graph, with its edges, until cleanup removes it, and an
                // upper layer may hold only deleted nodes (often just the entry), which would leave the layers below
                // without entry points.
                for (int lvl = entry.level; lvl > 0; lvl--) {
                    if (lvl > nodeLevel.level) {
                        gs.searchOneLayer(searchScoreProvider, 1, Float.NEGATIVE_INFINITY, lvl, bits);
                    } else {
                        gs.searchOneLayer(searchScoreProvider, beamWidth, Float.NEGATIVE_INFINITY, lvl, bits);
                        NodeScore[] neighbors = new NodeScore[gs.approximateResults.size()];
                        AtomicInteger index = new AtomicInteger();
                        // TODO extract an interface that lets us avoid the copy here and in toScratchCandidates
                        gs.approximateResults.foreach((neighbor, score) -> {
                            neighbors[index.getAndIncrement()] = new NodeScore(neighbor, score);
                        });
                        Arrays.sort(neighbors);
                        updateNeighborsOneLayer(lvl, nodeLevel.node, neighbors, naturalScratchPooled, inProgressBefore, concurrentScratchPooled, searchScoreProvider);
                    }
                    gs.setEntryPointsFromPreviousLayer();
                }

                // Now do the main search at layer 0
                // The threshold and the rerank floor are NEGATIVE_INFINITY, not 0.0f, as in the layer searches above and
                // in improveConnections. A score provider with a reranker only reranks candidates at or above the floor,
                // so a floor of 0 would drop the candidates with a negative score (DOT_PRODUCT, non-normalized vectors).
                result = gs.resume(beamWidth, beamWidth, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY);
            }

            updateNeighborsOneLayer(0, nodeLevel.node, result.getNodes(), naturalScratchPooled, inProgressBefore, concurrentScratchPooled, searchScoreProvider);

            graph.markComplete(nodeLevel);
        } catch (Exception e) {
            throw new RuntimeException(e);
        } finally {
            insertionsInProgress.remove(nodeLevel);
        }

        return IntStream.rangeClosed(0, nodeLevel.level).mapToLong(graph::ramBytesUsedOneNode).sum();
    }

    private void updateNeighborsOneLayer(int level, int node, NodeScore[] neighbors, NodeArray naturalScratchPooled, ConcurrentSkipListSet<NodeAtLevel> inProgressBefore, NodeArray concurrentScratchPooled, SearchScoreProvider ssp) {
        // Update neighbors with these candidates.
        // The DiskANN paper calls for using the entire set of visited nodes along the search path as
        // potential candidates, but in practice we observe neighbor lists being completely filled using
        // just the topK results.  (Since the Robust Prune algorithm prioritizes closer neighbors,
        // this means that considering additional nodes from the search path, that are by definition
        // farther away than the ones in the topK, would not change the result.)
        var natural = toScratchCandidates(neighbors, naturalScratchPooled);
        var concurrent = getConcurrentCandidates(level, node, inProgressBefore, concurrentScratchPooled, ssp.scoreFunction());
        updateNeighbors(level, node, natural, concurrent);
    }

    @VisibleForTesting
    public void setEntryPoint(int level, int node) {
        graph.updateEntryNode(new NodeAtLevel(level, node));
    }

    public void markNodeDeleted(int node) {
        graph.markDeleted(node);
    }

    /**
     * Remove nodes marked for deletion from the graph, and update neighbor lists
     * to maintain connectivity.  Not threadsafe with respect to other modifications;
     * the `synchronized` flag only prevents concurrent calls to this method.
     *
     * @return approximate size of memory no longer used
     */
    public synchronized long removeDeletedNodes() {
        // Take a snapshot of the nodes to delete
        var toDelete = graph.getDeletedNodes().copy();
        var nRemoved = toDelete.cardinality();
        if (nRemoved == 0) {
            return 0;
        }

        for (int currentLevel = 0; currentLevel <= graph.getMaxLevel(); currentLevel++) {
            final int level = currentLevel;  // Create effectively final copy for lambda
            // Compute new edges to insert.  If node j is deleted, we add edges (i, k)
            // whenever (i, j) and (j, k) are directed edges in the current graph.  This
            // strategy is proposed in "FreshDiskANN: A Fast and Accurate Graph-Based
            // ANN Index for Streaming Similarity Search" section 4.2.
            var newEdges = new ConcurrentHashMap<Integer, Set<Integer>>(); // new edges for key k are values v
            parallelExecutor.submit(() -> {
                IntStream.range(0, graph.getIdUpperBound()).parallel().forEach(i -> {
                    if (toDelete.get(i)) {
                        return;
                    }
                    for (var it = graph.getNeighborsIterator(level, i); it.hasNext(); ) {
                        var j = it.nextInt();
                        if (toDelete.get(j)) {
                            var newEdgesForI = newEdges.computeIfAbsent(i, __ -> ConcurrentHashMap.newKeySet());
                            for (var jt = graph.getNeighborsIterator(level, j); jt.hasNext(); ) {
                                int k = jt.nextInt();
                                if (i != k && !toDelete.get(k)) {
                                    newEdgesForI.add(k);
                                }
                            }
                        }
                    }
                });
            }).join();

            // Remove deleted nodes from neighbors lists;
            // Score the new edges, and connect the most diverse ones as neighbors
            simdExecutor.submit(() -> {
                newEdges.entrySet().stream().parallel().forEach(e -> {
                    // turn the new edges into a NodeArray
                    int node = e.getKey();
                    // each deleted node has ALL of its neighbors added as candidates, so using approximate
                    // scoring and then re-scoring only the best options later makes sense here
                    var sf = scoreProvider.searchProviderFor(node).scoreFunction();
                    var candidates = new NodeArray(graph.getDegree(level));
                    for (var k : e.getValue()) {
                        candidates.insertSorted(k, sf.similarityTo(k));
                    }

                    // it's unlikely, but possible, that all the potential replacement edges were to nodes that have also
                    // been deleted.  if that happens, keep the graph connected by adding random edges.
                    // (this is overly conservative -- really what we care about is that the end result of
                    // replaceDeletedNeighbors not be empty -- but we want to avoid having the node temporarily
                    // neighborless while concurrent searches run.  empirically, this only results in a little extra work.)
                    if (candidates.size() == 0) {
                        var R = ThreadLocalRandom.current();
                        // doing actual sampling-without-replacement is expensive so we'll loop a fixed number of times instead
                        for (int i = 0; i < 2 * graph.getDegree(level); i++) {
                            int randomNode = R.nextInt(graph.getIdUpperBound());
                            while (toDelete.get(randomNode)) {
                                randomNode = R.nextInt(graph.getIdUpperBound());
                            }
                            if (randomNode != node && !candidates.contains(randomNode) && graph.contains(level, randomNode)) {
                                float score = sf.similarityTo(randomNode);
                                candidates.insertSorted(randomNode, score);
                            }
                            if (candidates.size() == graph.getDegree(level)) {
                                break;
                            }
                        }
                    }

                    sf.release();
                    // remove edges to deleted nodes and add the new connections, maintaining diversity
                    graph.replaceDeletedNeighbors(level, node, toDelete, candidates);
                });
            }).join();
        }

        // Generally we want to keep entryPoint update and node removal distinct, because both can be expensive,
        // but if the entry point was deleted then we have no choice
        if (toDelete.get(graph.entryNode().node)) {
            // pick a random node at the top layer
            int newLevel = graph.getMaxLevel();
            int newEntry = -1;
            outer:
            while (newLevel >= 0) {
                for (var it = graph.getNodes(newLevel); it.hasNext(); ){
                    int i = it.nextInt();
                    if (!toDelete.get(i)) {
                        newEntry = i;
                        break outer;
                    }
                }
                newLevel--;
            }

            graph.updateEntryNode(newEntry >= 0 ? new NodeAtLevel(newLevel, newEntry) : null);
        }

        long memorySize = 0;

        // Remove the deleted nodes from the graph
        assert toDelete.cardinality() == nRemoved : "cardinality changed";
        for (int i = toDelete.nextSetBit(0); i != NO_MORE_DOCS; i = toDelete.nextSetBit(i + 1)) {
            int nDeletions = graph.removeNode(i);
            for (var iLayer = 0; iLayer < nDeletions; iLayer++) {
                memorySize += graph.ramBytesUsedOneNode(iLayer);
            }
        }
        return memorySize;
    }

    private void updateNeighbors(int level, int nodeId, NodeArray natural, NodeArray concurrent) {
        // if either natural or concurrent is empty, skip the merge
        NodeArray toMerge;
        if (concurrent.size() == 0) {
            toMerge = natural;
        } else if (natural.size() == 0) {
            toMerge = concurrent;
        } else {
            toMerge = NodeArray.merge(natural, concurrent);
        }
        // toMerge may be approximate-scored, but insertDiverse will compute exact scores for the diverse ones
        graph.addEdges(level, nodeId, toMerge, neighborOverflow);
    }

    private static NodeArray toScratchCandidates(NodeScore[] candidates, NodeArray scratch) {
        scratch.clear();
        for (var candidate : candidates) {
            scratch.addInOrder(candidate.node, candidate.score);
        }
        return scratch;
    }

    private NodeArray getConcurrentCandidates(int level,
                                              int newNode,
                                              Set<NodeAtLevel> inProgress,
                                              NodeArray scratch,
                                              ScoreFunction scoreFunction)
    {
        scratch.clear();
        for (NodeAtLevel n : inProgress) {
            if (n.node == newNode || n.level < level) {
                continue;
            }
            scratch.insertSorted(n.node, scoreFunction.similarityTo(n.node));
        }
        return scratch;
    }

    @Override
    public void close() throws IOException {
        scoreProvider.releaseBuildCaches();
        try {
            searchers.close();
        } catch (Exception e) {
            ExceptionUtils.throwIoException(e);
        }
    }

    @Override
    public long ramBytesUsed() {
        int OH = RamUsageEstimator.NUM_BYTES_OBJECT_HEADER;
        int REF = RamUsageEstimator.NUM_BYTES_OBJECT_REF;

        // Shallow size of this object: header + all fields
        // Primitive fields: beamWidth(int), dimension(int), neighborOverflow(float),
        //                   alpha(float), addHierarchy(boolean), refineFinalGraph(boolean)
        // Reference fields: naturalScratch, concurrentScratch, graph, insertionsInProgress,
        //                   scoreProvider, simdExecutor, parallelExecutor, searchers, rng
        long size = OH + 9L * REF + Integer.BYTES * 2 + Float.BYTES * 2 + 2;

        // The graph is the dominant memory consumer
        size += graph.ramBytesUsed();

        // insertionsInProgress: ConcurrentSkipListSet — typically small during measurement,
        // but account for object overhead plus per-entry cost
        long inProgressEntrySize = OH + 2L * REF + Integer.BYTES + Integer.BYTES; // NodeAtLevel + skip list node
        size += OH + REF + (long) insertionsInProgress.size() * inProgressEntrySize;

        // Per-thread scratch, kept for the life of the builder: each inserting thread's searcher and neighbor arrays
        size += searchers.sum(GraphSearcher::ramBytesUsed)
                + naturalScratch.sum(NodeArray::ramBytesUsed) + concurrentScratch.sum(NodeArray::ramBytesUsed);

        return size;
    }

    private static class ExcludingBits implements Bits {
        private final int excluded;

        public ExcludingBits(int excluded) {
            this.excluded = excluded;
        }

        @Override
        public boolean get(int index) {
            return index != excluded;
        }
    }

    @Deprecated
    public void load(RandomAccessReader in) throws IOException {
        if (graph.size(0) != 0) {
            throw new IllegalStateException("Cannot load into a non-empty graph");
        }

        int maybeMagic = in.readInt();
        int version; // This is not used in V4 but may be useful in the future, putting it as a placeholder.
        if (maybeMagic != OnHeapGraphIndex.MAGIC) {
            // JVector 3 format, no magic or version, starts straight off with the number of nodes
            version = 3;
            int size = maybeMagic;
            loadV3(in, size);
        } else {
            version = in.readInt();
            if (version != 4) {
                throw new IOException("Unsupported version: " + version);
            }
            loadV4(in);
        }
    }

    @Deprecated
    private void loadV4(RandomAccessReader in) throws IOException {
        if (graph.size(0) != 0) {
            throw new IllegalStateException("Cannot load into a non-empty graph");
        }

        int layerCount = in.readInt();
        var layerDegrees = new ArrayList<Integer>(layerCount);
        for (int level = 0; level < layerCount; level++) {
            layerDegrees.add(in.readInt());
        }

        int entryNode = in.readInt();

        Map<Integer, Integer> nodeLevelMap = new HashMap<>();

        // Read layer info
        for (int level = 0; level < layerCount; level++) {
            int layerSize = in.readInt();
            for (int i = 0; i < layerSize; i++) {
                int nodeId = in.readInt();
                int nNeighbors = in.readInt();

                var searchProvider = scoreProvider.searchProviderFor(nodeId);
                ScoreFunction sf;
                if (level > 0 || searchProvider.reranker() == null) {
                    sf = searchProvider.scoreFunction();
                } else {
                    sf = searchProvider.exactScoreFunction();
                }

                var ca = new NodeArray(nNeighbors);
                for (int j = 0; j < nNeighbors; j++) {
                    int neighbor = in.readInt();
                    float score = in.readFloat();
                    ca.addInOrder(neighbor, sf.similarityTo(neighbor));
                }
                searchProvider.release();
                graph.connectNode(level, nodeId, ca);
                nodeLevelMap.put(nodeId, level);
            }
        }

        for (var k : nodeLevelMap.keySet()) {
            NodeAtLevel nal = new NodeAtLevel(nodeLevelMap.get(k), k);
            graph.markComplete(nal);
        }

        graph.setDegrees(layerDegrees);
        if (entryNode != GraphIndex.ENTRY_NODE_ABSENT) {
            graph.updateEntryNode(new NodeAtLevel(graph.getMaxLevel(), entryNode));
        }
    }

    @Deprecated
    private void loadV3(RandomAccessReader in, int size) throws IOException {
        if (graph.size() != 0) {
            throw new IllegalStateException("Cannot load into a non-empty graph");
        }

        int entryNode = in.readInt();
        int maxDegree = in.readInt();

        for (int i = 0; i < size; i++) {
            int nodeId = in.readInt();
            int nNeighbors = in.readInt();

            var searchProvider = scoreProvider.searchProviderFor(nodeId);
            ScoreFunction sf;
            if (searchProvider.reranker() == null) {
                sf = searchProvider.scoreFunction();
            } else {
                sf = searchProvider.exactScoreFunction();
            }

            var ca = new NodeArray(nNeighbors);
            for (int j = 0; j < nNeighbors; j++) {
                int neighbor = in.readInt();
                ca.addInOrder(neighbor, sf.similarityTo(neighbor));
            }
            searchProvider.release();
            graph.connectNode(0, nodeId, ca);
            graph.markComplete(new NodeAtLevel(0, nodeId));
        }

        if (entryNode != GraphIndex.ENTRY_NODE_ABSENT) {
            graph.updateEntryNode(new NodeAtLevel(0, entryNode));
        }
        graph.setDegrees(List.of(maxDegree));
    }

    /**
     * Convenience method to build a new graph from an existing one, with the addition of new nodes.
     * This is useful when we want to merge a new set of vectors into an existing graph that is already on disk.
     * <p>
     * Loading and extending an existing graph does not guarantee removal of previously stored
     * duplicate neighbor IDs. Rebuild from vectors to regenerate all neighborhoods with ID uniqueness.
     *
     * @param in a reader from which to read the on-heap graph.
     * @param newVectors a super set RAVV containing the new vectors to be added to the graph as well as the old ones that are already in the graph
     * @param buildScoreProvider the provider responsible for calculating build scores.
     * @param startingNodeOffset the offset in the newVectors RAVV where the new vectors start
     * @param beamWidth the width of the beam used during the graph building process.
     * @param overflowRatio the ratio of extra neighbors to allow temporarily when inserting a node.
     * @param alpha the weight factor for balancing score computations.
     * @return the in-memory representation of the graph index.
     * @throws IOException if an I/O error occurs during the graph loading or conversion process.
     */
    @Experimental
    public static GraphIndex buildAndMergeNewNodes(RandomAccessReader in,
                                                    RemappedRandomAccessVectorValues newVectors,
                                                    BuildScoreProvider buildScoreProvider,
                                                    int startingNodeOffset,
                                                    int beamWidth,
                                                    float overflowRatio,
                                                    float alpha) throws IOException {

            return buildAndMergeNewNodes(in, newVectors, buildScoreProvider, startingNodeOffset, beamWidth, overflowRatio, alpha, PhysicalCoreExecutor.pool(), ForkJoinPool.commonPool());
    }

    /**
     * Convenience method to build a new graph from an existing one, with the addition of new nodes.
     * This is useful when we want to merge a new set of vectors into an existing graph that is already on disk.
     * <p>
     * Loading and extending an existing graph does not guarantee removal of previously stored
     * duplicate neighbor IDs. Rebuild from vectors to regenerate all neighborhoods with ID uniqueness.
     *
     * @param in a reader from which to read the on-heap graph.
     * @param newVectors a super set RAVV containing the new vectors to be added to the graph as well as the old ones that are already in the graph
     * @param buildScoreProvider the provider responsible for calculating build scores.
     * @param startingNodeOffset the offset in the newVectors RAVV where the new vectors start
     * @param beamWidth the width of the beam used during the graph building process.
     * @param overflowRatio the ratio of extra neighbors to allow temporarily when inserting a node.
     * @param alpha the weight factor for balancing score computations.
     * @param simdExecutor the ForkJoinPool executor used for SIMD tasks during graph building.
     * @param parallelExecutor the ForkJoinPool executor used for general parallelization during graph building.
     *
     * @return the in-memory representation of the graph index.
     * @throws IOException if an I/O error occurs during the graph loading or conversion process.
     */
    @Experimental
    public static GraphIndex buildAndMergeNewNodes(RandomAccessReader in,
                                                    RemappedRandomAccessVectorValues newVectors,
                                                    BuildScoreProvider buildScoreProvider,
                                                    int startingNodeOffset,
                                                    int beamWidth,
                                                    float overflowRatio,
                                                    float alpha,
                                                    ForkJoinPool simdExecutor,
                                                    ForkJoinPool parallelExecutor) throws IOException {
        // TODO is looks like the graph is not properly remapped based on the new ordinals but it just retains the old ones.
        //  However, the new inserted vectors do have the new ordinals, so recall:
        //  - recall will be severely affected
        //  - there may be repeated IDs
        //  As a consequence, OnHeapGraphIndexTest.testIncrementalInsertionFromOnDiskIndex_withNonIdentityOrdinalMapping has been disabled for now.
        //  Leaving this note for future reference and as a warning on this experimental function.

        var diversityProvider = new VamanaDiversityProvider(buildScoreProvider, alpha);

        try (MutableGraphIndex graph = OnHeapGraphIndex.load(in, newVectors.dimension(), overflowRatio, diversityProvider,
                buildScoreProvider.similarityFunction());) {

            GraphIndexBuilder builder = GraphIndexBuilder.builder(buildScoreProvider, newVectors.dimension(), graph)
                    .withBeamWidth(beamWidth)
                    .withNeighborOverflow(overflowRatio)
                    .withAlpha(alpha)
                    .withSimdExecutor(simdExecutor)
                    .withParallelExecutor(parallelExecutor)
                    .build();

            // parallel graph construction from the merge documents Ids
            addGraphNodesInParallel(simdExecutor, builder, newVectors, startingNodeOffset, newVectors.size());

            builder.cleanup();
            return builder.getGraph();
        }
    }
}
