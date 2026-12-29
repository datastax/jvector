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

package io.github.jbellis.jvector.graph.similarity;

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.graph.InPlaceVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessByteVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.RemappedRandomAccessVectorValues;
import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.quantization.AffineInt8Vectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.ASHSymmetricScorer;
import io.github.jbellis.jvector.graph.VectorValues;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.quantization.BQVectors;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.util.ExceptionUtils;
import io.github.jbellis.jvector.util.ThreadScratch;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import java.nio.ByteOrder;
import java.util.Objects;
import java.util.function.Supplier;

/**
 * Encapsulates comparing node distances for GraphIndexBuilder.
 * <p>
 * A provider may hold resources for scoring, such as the per-thread copies of a value-shared source that the exact
 * providers read through; {@link #close} releases them. A {@link io.github.jbellis.jvector.graph.GraphIndexBuilder}
 * closes a provider it made itself from the caller's vectors. A provider the caller makes and passes in is the
 * caller's to close, once the builder is done with it (after {@code cleanup()} and the last scoring).
 */
public interface BuildScoreProvider extends AutoCloseable {
    /**
     * Releases what the provider holds for scoring, such as the per-thread copies of a value-shared source; the source
     * itself stays open. Call once no thread is scoring with the provider. A provider used after it is closed makes
     * new copies, which a later close releases. Does nothing by default.
     */
    @Override
    default void close() {
    }

    /**
     * Drops caches kept only to speed up building, such as PQ centroid-pair tables. The builder calls this when a
     * build phase ends ({@link io.github.jbellis.jvector.graph.GraphIndexBuilder#cleanup()} and close); later scoring
     * recreates what it needs. Builds running at the same time may share a model, whose caches one build's release
     * makes the others recreate (slower, scores unchanged), but not one set of compressed vectors.
     */
    default void releaseBuildCaches() {
    }

    VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();

    /**
     * @return true if the primary score functions used for construction are exact.  This
     * is modestly redundant, but it saves having to allocate new Search/Diversity provider
     * objects in some hot construction loops.
     */
    boolean isExact();

    /**
     * The similarity these scores estimate, which a graph built with this provider records as its own; null when the
     * provider does not say, or scores int8 vectors (see {@link #byteSimilarityFunction}).
     */
    default VectorSimilarityFunction similarityFunction() {
        return null;
    }

    /** The similarity of int8 vectors these scores compute, or null when the provider scores float vectors. */
    default ByteVectorSimilarityFunction byteSimilarityFunction() {
        return null;
    }

    /**
     * @return the approximate centroid of the known nodes.  We use the closest node
     * to this centroid as the graph entry point, so this is called when the entry point is deleted
     * or every time the graph size doubles.
     * <p>
     * This is not called on a path that blocks searches or modifications, so it is okay for it to be O(N).
     */
    VectorFloat<?> approximateCentroid();

    /**
     * Create a search score provider to use *internally* during construction.
     * <p>
     * "Internally" means that this may differ from a typical SSP in that it may use
     * approximate scores *without* reranking.  (In this case, reranking will be done
     * separately by the ConcurrentNeighborSet diversity code.)
     * <p>
     * @param vector the query vector to provide similarity scores against
     */
    SearchScoreProvider searchProviderFor(VectorFloat<?> vector);

    /**
     * Create a search score provider to use *internally* during construction, for a byte (int8) query vector.
     * <p>
     * The default implementation throws {@link UnsupportedOperationException}; only
     * {@link #byteVectorScoreProvider} overrides it.
     *
     * @param vector the int8 query vector to provide similarity scores against
     */
    default SearchScoreProvider searchProviderFor(ByteSequence<?> vector) {
        throw new UnsupportedOperationException(
                "This BuildScoreProvider does not support byte-vector queries; " +
                "use byteVectorScoreProvider() to construct a byte-vector builder");
    }

    /**
     * Create a search score provider to use *internally* during construction.
     * <p>
     * "Internally" means that this may differ from a typical SSP in that it may use
     * approximate scores *without* reranking.  (In this case, reranking will be done
     * separately by the ConcurrentNeighborSet diversity code.)
     * <p>
     * @param node1 the graph node to provide similarity scores against
     */
    SearchScoreProvider searchProviderFor(int node1);

    /**
     * Create a score provider to use internally during construction.
     * <p>
     * The difference between the diversity provider and the search provider is
     * that the diversity provider is only expected to be used a few dozen times per node,
     * which influences the implementation choices.
     * <p>
     * When scoring is approximate, the scores from the search and diversity provider
     * must be consistent, i.e. mixing different types of CompressedVectors will cause problems.
     */
    SearchScoreProvider diversityProviderFor(int node1);

    /**
     * Create the diversity provider's score function. See {@link #diversityProviderFor(int)} for documentation
     * on the use of the ScoreFunction.
     */
    default ScoreFunction diversityScoreFunctionFor(int node1) {
        return diversityProviderFor(node1).scoreFunction();
    }

    /**
     * Called on the pruning thread at the start of each diversity prune, before its {@link #diversityScoreFunctionFor}
     * calls. Providers that keep per-prune state reset it here, and a provider that wraps another must pass it on: a
     * wrapper that doesn't can make PQ diversity scoring reuse vectors decoded before a node's codes changed.
     */
    default void beginDiversityPrune() {
    }

    /**
     * Returns a BSP that performs exact score comparisons using the given RandomAccessVectorValues and VectorSimilarityFunction.
     *
     * Helper method for the special case that mapping between graph node IDs and ravv ordinals is the identity function.
     */
    static BuildScoreProvider randomAccessScoreProvider(RandomAccessVectorValues ravv, int[] graphToRavvOrdMap, VectorSimilarityFunction similarityFunction) {
        return randomAccessScoreProvider(new RemappedRandomAccessVectorValues(ravv, graphToRavvOrdMap), similarityFunction);
    }

    /**
     * Returns a BSP that performs exact score comparisons using the given RandomAccessVectorValues and VectorSimilarityFunction.
     * graphToRavvOrdMap maps graph node IDs to ravv ordinals.
     */
    static BuildScoreProvider randomAccessScoreProvider(RandomAccessVectorValues ravv, VectorSimilarityFunction similarityFunction) {
        if (ravv instanceof InPlaceVectorValues && VectorUtil.supportsInPlaceScoring()) {
            return inPlaceScoreProvider((InPlaceVectorValues) ravv, similarityFunction);
        }
        // We need two sources of vectors in order to perform diversity check comparisons without
        // colliding.  ThreadLocalSupplier makes this a no-op if the RAVV is actually un-shared.
        Supplier<RandomAccessVectorValues> vectors = ravv.threadLocalSupplier();
        Supplier<RandomAccessVectorValues> vectorsCopy = ravv.threadLocalSupplier();

        return new BuildScoreProvider() {
            @Override
            public VectorSimilarityFunction similarityFunction() {
                return similarityFunction;
            }

            /// Exact scores against `node1`.
            ///
            /// For a value-shared source the anchor is read on the first comparison and kept as
            /// a private copy, so creating a score function reads nothing, later reads through the
            /// same views can't overwrite the anchor, and each comparison reads only `node2`.
            private ScoreFunction.ExactScoreFunction scoreFunctionFor(int node1) {
                if (ravv.isValueShared()) {
                    return new ScoreFunction.ExactScoreFunction() {
                        private VectorFloat<?> anchor;

                        @Override
                        public float similarityTo(int node2) {
                            var a = anchor;
                            if (a == null) {
                                anchor = a = vts.createFloatVector(ravv.dimension());
                                vectors.get().getVectorInto(node1, a, 0);
                            }
                            return similarityFunction.compare(a, vectorsCopy.get().getVector(node2));
                        }
                    };
                }
                var vector = vectors.get().getVector(node1);
                return new VectorValuesScoreFunction(vector, similarityFunction, vectorsCopy.get());
            }

            @Override
            public boolean isExact() {
                return true;
            }

            @Override
            public VectorFloat<?> approximateCentroid() {
                var vv = vectors.get();
                var centroid = vts.createFloatVector(vv.dimension());
                int size = vv.size();
                for (int i = 0; i < size; i++) {
                    var v = vv.getVector(i);
                    if (v != null) VectorUtil.addInPlace(centroid, v);
                }
                VectorUtil.scale(centroid, 1.0f / size);
                return centroid;
            }

            @Override
            public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
                // Construction keeps the standard stopping rule for full-precision scores.
                var vc = vectorsCopy.get();
                return new DefaultSearchScoreProvider(DefaultSearchScoreProvider.exactScoreFunction(vector, similarityFunction, vc));
            }

            @Override
            public SearchScoreProvider searchProviderFor(int node1) {
                return new DefaultSearchScoreProvider(scoreFunctionFor(node1));
            }

            @Override
            public SearchScoreProvider diversityProviderFor(int node1) {
                return new DefaultSearchScoreProvider(scoreFunctionFor(node1));
            }

            @Override
            public ScoreFunction diversityScoreFunctionFor(int node1) {
                return scoreFunctionFor(node1);
            }
            @Override
            public void close() {
                ExceptionUtils.closeAll(null, vectors, vectorsCopy);
            }
        };
    }

    /**
     * Returns a BSP that performs approximate score comparisons using the given PQVectors,
     * with reranking performed using RandomAccessVectorValues (which is intended to be
     * InlineVectorValues for building incrementally, but should technically
     * work with any RAVV implementation).
     * This class is not thread safe, we should never publish its results to another thread.
     */
    static BuildScoreProvider pqBuildScoreProvider(VectorSimilarityFunction vsf, PQVectors pqv) {
        int dimension = pqv.getOriginalSize() / Float.BYTES;
        // held here, as a pool may erase its threads' locals between tasks
        final ThreadScratch<VectorFloat<?>> reusableVector = new ThreadScratch<>(() -> vts.createFloatVector(dimension));

        return new BuildScoreProvider() {
            @Override
            public VectorSimilarityFunction similarityFunction() {
                return vsf;
            }

            @Override
            public boolean isExact() {
                return false;
            }

            @Override
            public ScoreFunction diversityScoreFunctionFor(int node1) {
                // like searchProviderFor, this skips reranking; diversity scores code pairs straight
                // from the PQ codebooks
                return pqv.diversityFunctionFor(node1, vsf);
            }

            @Override
            public void releaseBuildCaches() {
                pqv.releaseBuildCaches();
            }

            @Override
            public void beginDiversityPrune() {
                pqv.beginDiversityPrune();
            }

            @Override
            public SearchScoreProvider diversityProviderFor(int node1) {
                var asf = diversityScoreFunctionFor(node1);
                return new DefaultSearchScoreProvider(asf);
            }

            @Override
            public SearchScoreProvider searchProviderFor(int node1) {
                VectorFloat<?> decoded = reusableVector.get();
                pqv.decodeForBuild(node1, decoded);
                return searchProviderFor(decoded);
            }

            @Override
            public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
                // deliberately skips reranking even though we are using an approximate score function
                return new DefaultSearchScoreProvider(pqv.precomputedScoreFunctionFor(vector, vsf));
            }

            @Override
            public VectorFloat<?> approximateCentroid() {
                return pqv.getCompressor().getOrComputeCentroid();
            }
        };
    }


    /**
     * Returns a BSP that performs exact score comparisons using the given
     * {@link RandomAccessByteVectorValues} and {@link ByteVectorSimilarityFunction}.
     * All scoring is byte×byte with no float32 round-trip.
     */
    static BuildScoreProvider byteVectorScoreProvider(RandomAccessByteVectorValues ravv, ByteVectorSimilarityFunction bvsf) {
        var vectors     = ravv.threadLocalSupplier();
        var vectorsCopy = ravv.threadLocalSupplier();

        return new BuildScoreProvider() {
            @Override
            public ByteVectorSimilarityFunction byteSimilarityFunction() {
                return bvsf;
            }

            /// Exact scores against `node1`.
            ///
            /// For a value-shared source the anchor is read on the first comparison and kept as
            /// a private copy, so creating a score function reads nothing, later reads through the
            /// same views can't overwrite the anchor, and each comparison reads only `node2`.
            private ScoreFunction.ExactScoreFunction scoreFunctionFor(int node1) {
                if (ravv.isValueShared()) {
                    return new ScoreFunction.ExactScoreFunction() {
                        private ByteSequence<?> anchor;

                        @Override
                        public float similarityTo(int node2) {
                            var a = anchor;
                            if (a == null) {
                                anchor = a = vts.createByteSequence(ravv.dimension());
                                vectors.get().getVectorInto(node1, a, 0);
                            }
                            return bvsf.compare(a, vectorsCopy.get().getVector(node2));
                        }
                    };
                }
                var vector = vectors.get().getVector(node1);
                var vc = vectorsCopy.get();
                return node2 -> bvsf.compare(vector, vc.getVector(node2));
            }

            @Override
            public boolean isExact() {
                return true;
            }

            @Override
            public VectorFloat<?> approximateCentroid() {
                var vv = vectors.get();
                var centroid = vts.createFloatVector(vv.dimension());
                for (int i = 0; i < vv.size(); i++) {
                    var v = vv.getVector(i);
                    if (v == null) continue;
                    for (int d = 0; d < vv.dimension(); d++) {
                        centroid.set(d, centroid.get(d) + v.get(d));
                    }
                }
                VectorUtil.scale(centroid, 1.0f / vv.size());
                return centroid;
            }

            @Override
            public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
                throw new UnsupportedOperationException(
                        "byteVectorScoreProvider does not support float query vectors; use searchProviderFor(int node)");
            }

            @Override
            public SearchScoreProvider searchProviderFor(ByteSequence<?> vector) {
                // Graph insertions and queries both arrive here, so this is where each vector is checked once.
                var q = bvsf.similarityInput(vector);
                var vc = vectorsCopy.get();
                var sf = (ScoreFunction.ExactScoreFunction) node2 -> bvsf.compare(q, vc.getVector(node2));
                return new DefaultSearchScoreProvider(sf);
            }

            @Override
            public SearchScoreProvider searchProviderFor(int node1) {
                return new DefaultSearchScoreProvider(scoreFunctionFor(node1));
            }

            @Override
            public SearchScoreProvider diversityProviderFor(int node1) {
                return searchProviderFor(node1);
            }

            @Override
            public ScoreFunction diversityScoreFunctionFor(int node1) {
                return scoreFunctionFor(node1);
            }
            @Override
            public void close() {
                ExceptionUtils.closeAll(null, vectors, vectorsCopy);
            }
        };
    }

    static BuildScoreProvider bqBuildScoreProvider(BQVectors bqv) {
        return bqBuildScoreProvider(bqv, null);
    }

    /**
     * As {@link #bqBuildScoreProvider(BQVectors)}, for a graph searched with {@code similarity}, which the binary
     * codes approximate and the graph records as its own.
     */
    static BuildScoreProvider bqBuildScoreProvider(VectorSimilarityFunction similarity, BQVectors bqv) {
        return bqBuildScoreProvider(bqv, Objects.requireNonNull(similarity, "similarity"));
    }

    private static BuildScoreProvider bqBuildScoreProvider(BQVectors bqv, VectorSimilarityFunction similarity) {
        return new BuildScoreProvider() {
            @Override
            public VectorSimilarityFunction similarityFunction() {
                return similarity;
            }

            @Override
            public boolean isExact() {
                return false;
            }

            @Override
            public VectorFloat<?> approximateCentroid() {
                // centroid = zeros is actually a decent approximation
                return vts.createFloatVector(bqv.getCompressor().getOriginalDimension());
            }

            @Override
            public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
                return new DefaultSearchScoreProvider(bqv.precomputedScoreFunctionFor(vector, null));
            }

            @Override
            public SearchScoreProvider searchProviderFor(int node1) {
                return new DefaultSearchScoreProvider(diversityScoreFunctionFor(node1));
            }

            @Override
            public SearchScoreProvider diversityProviderFor(int node1) {
                return searchProviderFor(node1);
            }

            @Override
            public ScoreFunction diversityScoreFunctionFor(int node1) {
                var encoded1 = bqv.get(node1);
                return new ScoreFunction() {
                    @Override
                    public boolean isExact() {
                        return false;
                    }

                    @Override
                    public float similarityTo(int node2) {
                        return bqv.similarityBetween(encoded1, bqv.get(node2));
                    }
                };
            }
        };
    }

    /**
     * Returns a BSP that performs approximate score comparisons using the given ASHVectors.
     *
     * <p>Scores use the similarity the ASH model was trained for.
     *
     * <p><b>Construction (node-node) scoring:</b> Uses symmetric ASH–ASH dot-product approximation
     * computed from the complete encoded payload + per-vector header fields (scale, offset).
     *
     * <p><b>Query (vector-node) scoring:</b> Delegates to ASHVectors' query-time score function
     * (asymmetric float query → ASH vector).
     *
     * <p><b>Constraint:</b> This provider requires {@code C=1} (single landmark).
     */
    static BuildScoreProvider ashBuildScoreProvider(ASHVectors ashv) {
        final VectorSimilarityFunction vsf = ashv.similarityFunction();

        final AsymmetricHashing ash = ashv.getCompressor();
        if (ash.landmarkCount != 1) {
            throw new IllegalArgumentException("ASH build scoring requires landmarkCount==1, got " + ash.landmarkCount);
        }

        final var symmetric = new ASHSymmetricScorer(ashv);

        return new BuildScoreProvider() {
            @Override
            public VectorSimilarityFunction similarityFunction() {
                return vsf;
            }

            @Override
            public boolean isExact() {
                return false;
            }

            @Override
            public VectorFloat<?> approximateCentroid() {
                // In the C=1 case, ASH uses the dataset mean as its single landmark.
                // Return a copy so callers can't mutate ASH's internal landmark.
                return ash.landmarks[0].copy();
            }

            @Override
            public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
                // Query-time asymmetric scoring is already implemented by ASHVectors.
                return new DefaultSearchScoreProvider(ashv.precomputedScoreFunctionFor(vector, vsf), null, vsf);
            }

            @Override
            public SearchScoreProvider searchProviderFor(int node1) {
                // A stored node's length is not kept; the largest encoded length bounds it.
                float m = ash.maxEncodedNorm();
                return new DefaultSearchScoreProvider(symmetric.scoreFunctionFor(node1), null, vsf, m * m);
            }

            @Override
            public SearchScoreProvider diversityProviderFor(int node1) {
                // Keep search/diversity consistent for approximate scoring.
                return searchProviderFor(node1);
            }
        };
    }

    /**
     * Returns a BSP that performs approximate score comparisons using the given Affine INT8 (AINT8) rows, with the
     * similarity they were quantized for. Every node must have its row before it is added to the graph, as
     * {@link AffineInt8Quantization#encodeAll} or {@link AffineInt8Vectors#encodeAndSet} gives it.
     */
    @Experimental
    static BuildScoreProvider aint8BuildScoreProvider(AffineInt8Vectors vectors) {
        return vectors.buildScoreProvider();
    }

    /**
     * {@link #randomAccessScoreProvider(RandomAccessVectorValues, VectorSimilarityFunction)} for a source whose vectors
     * are stored in native memory, when the provider scores them in place: the same provider, with each compared
     * node's vector read in place at its stored address, or copied out as there when it has none.
     */
    private static BuildScoreProvider inPlaceScoreProvider(InPlaceVectorValues ravv, VectorSimilarityFunction similarityFunction) {
        // We need two sources of vectors in order to perform diversity check comparisons without
        // colliding.  ThreadLocalSupplier makes this a no-op if the RAVV is actually un-shared.
        Supplier<RandomAccessVectorValues> vectors = ravv.threadLocalSupplier();
        Supplier<RandomAccessVectorValues> vectorsCopy = ravv.threadLocalSupplier();
        ByteOrder order = ravv.storedByteOrder();

        return new BuildScoreProvider() {
            @Override
            public VectorSimilarityFunction similarityFunction() {
                return similarityFunction;
            }

            /// Exact scores against `node1`.
            ///
            /// For a value-shared source the anchor is read on the first comparison and kept as
            /// a private copy, so creating a score function reads nothing, later reads through the
            /// same views can't overwrite the anchor, and each comparison reads only `node2`.
            private ScoreFunction.ExactScoreFunction scoreFunctionFor(int node1) {
                if (ravv.isValueShared()) {
                    return new ScoreFunction.ExactScoreFunction() {
                        private VectorFloat<?> anchor;

                        @Override
                        public float similarityTo(int node2) {
                            var a = anchor;
                            if (a == null) {
                                anchor = a = vts.createFloatVector(ravv.dimension());
                                vectors.get().getVectorInto(node1, a, 0);
                            }
                            var values = (InPlaceVectorValues) vectorsCopy.get();
                            long address = values.storedAddress(node2);
                            if (address <= 0) return copied(a, values, node2);
                            return similarityFunction.compare(a, address, order);
                        }

                        // A vector without an address: the copy path, kept out of the hot method.
                        private float copied(VectorFloat<?> a, RandomAccessVectorValues values, int node2) {
                            return similarityFunction.compare(a, values.getVector(node2));
                        }
                    };
                }
                var vector = vectors.get().getVector(node1);
                return new InPlaceValuesScoreFunction(vector, similarityFunction, (InPlaceVectorValues) vectorsCopy.get(), order);
            }

            @Override
            public boolean isExact() {
                return true;
            }

            @Override
            public VectorFloat<?> approximateCentroid() {
                var vv = vectors.get();
                var centroid = vts.createFloatVector(vv.dimension());
                int size = vv.size();
                for (int i = 0; i < size; i++) {
                    var v = vv.getVector(i);
                    if (v != null) VectorUtil.addInPlace(centroid, v);
                }
                VectorUtil.scale(centroid, 1.0f / size);
                return centroid;
            }

            @Override
            public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
                // Construction keeps the standard stopping rule for full-precision scores.
                var vc = (InPlaceVectorValues) vectorsCopy.get();
                return new DefaultSearchScoreProvider(new InPlaceValuesScoreFunction(vector, similarityFunction, vc, order));
            }

            @Override
            public SearchScoreProvider searchProviderFor(int node1) {
                return new DefaultSearchScoreProvider(scoreFunctionFor(node1));
            }

            @Override
            public SearchScoreProvider diversityProviderFor(int node1) {
                return new DefaultSearchScoreProvider(diversityFunctionFor(node1));
            }

            @Override
            public ScoreFunction diversityScoreFunctionFor(int node1) {
                return diversityFunctionFor(node1);
            }

            /// Exact scores against `node1` for a diversity check, which scores one pair at a time and runs for every
            /// neighbor list an insert touches. When `node1` has an address it is read in place too, so a check copies
            /// no vector ({@link InPlacePairScoreFunction}); a `node1` without one is scored as {@link #scoreFunctionFor}.
            private ScoreFunction.ExactScoreFunction diversityFunctionFor(int node1) {
                var values = (InPlaceVectorValues) vectorsCopy.get();
                long address1 = values.storedAddress(node1);
                if (address1 <= 0) return scoreFunctionFor(node1);
                return new InPlacePairScoreFunction(address1, values, similarityFunction, order);
            }
            @Override
            public void close() {
                ExceptionUtils.closeAll(null, vectors, vectorsCopy);
            }
        };
    }
}
