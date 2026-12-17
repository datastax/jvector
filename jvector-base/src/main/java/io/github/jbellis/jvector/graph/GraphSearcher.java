/*
 * All changes to the original code are Copyright DataStax, Inc.
 *
 * Please see the included license file for details.
 */

/*
 * Original license:
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.jbellis.jvector.graph;

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.api.IndexSearcher;
import io.github.jbellis.jvector.graph.GraphIndex.NodeAtLevel;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.BoundedLongHeap;
import io.github.jbellis.jvector.util.GrowableLongHeap;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.agrona.collections.Int2ObjectHashMap;
import org.agrona.collections.IntHashSet;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;


/**
 * Searches a graph to find nearest neighbors to a query vector. For more background on the
 * search algorithm, see {@link GraphIndex}.
 */
public class GraphSearcher implements IndexSearcher {
    private static final Logger logger = LoggerFactory.getLogger(GraphSearcher.class);
    /** Whether the one-off {@code search(..., vectors, similarityFunction, graph, ...)} has warned of a mismatch. */
    private static final java.util.concurrent.atomic.AtomicBoolean oneOffMismatchLogged =
            new java.util.concurrent.atomic.AtomicBoolean();
    /** Whether a search has warned that its score provider names another similarity than the index's. */
    private static final java.util.concurrent.atomic.AtomicBoolean providerMismatchLogged =
            new java.util.concurrent.atomic.AtomicBoolean();

    /** The graph this searcher was created for, whose recorded similarity function it searches by; null when created from a view. */
    private final GraphIndex graph;
    private GraphIndex.View view;
    // The searched index's similarity, or null when it is unknown; every score of the index uses it.
    private final VectorSimilarityFunction similarity;

    // Scratch data structures that are used in each {@link #searchInternal} call. These can be expensive
    // to allocate, so they're cleared and reused across calls.
    private final NodeQueue candidates;
    final NodeQueue approximateResults;
    private final NodeQueue rerankedResults;
    private final IntHashSet visited;
    // the marker passed to processNeighbors for the visited set; created once per searcher, since it captures
    // nothing but the final visited set
    private final GraphIndex.IntMarker visitedMarker;
    private final NodesUnsorted evictedResults;
    // Nodes that a call of this search expanded at layer 0 and then evicted, on a view whose neighbor lists cannot
    // change. All their neighbors are visited, so expanding them again would score nothing (see searchLayer0).
    private final IntHashSet expandedEvicted = new IntHashSet();
    // Set when a layer-0 call completes; cleared by setView, a new search and each call's start. While it is set,
    // the nodes in evictedResults were expanded on the current view.
    private boolean evictedExpandedOnView;
    // Scored nodes that the current layer search can no longer expand (see searchOneLayer); they return to the
    // candidates at the next layer search, so a later layer or resume() sees the same candidates as before.
    private final NodesUnsorted deferredCandidates;
    // The neighbors scored by one expansion, collected by the view (see searchOneLayer). NodesUnsorted.add is
    // small, so the JIT inlines it into the view whatever order the methods are compiled in.
    private final NodesUnsorted scoredNeighbors = new NodesUnsorted(64);
    private final GraphIndex.NeighborProcessor collectScored = scoredNeighbors::add;

    // Search parameters that we save here for use by resume()
    private Bits acceptOrds;
    private SearchScoreProvider scoreProvider;
    private CachingReranker cachingReranker;
    // the layer-0 threshold of the last search or resume, which resume(additionalK, rerankK) applies again
    private float resumeThreshold = Float.NEGATIVE_INFINITY;

    private boolean pruneSearch;
    private boolean boundCandidates = true;
    private boolean adaptiveTerminationEnabled = false;
    private float adaptiveTerminationGamma = AdaptiveTermination.DEFAULT_GAMMA;
    private final AdaptiveTermination adaptiveTermination = new AdaptiveTermination();
    // The best rerankK accepted nodes scored so far in the current layer search, worst on top.
    private final NodeQueue bestScored = new NodeQueue(new BoundedLongHeap(100), NodeQueue.Order.MIN_HEAP);
    // Adaptively: the best CAP_FACTOR * rerankK accepted nodes scored so far, whose worst score caps the search.
    private final NodeQueue capScored = new NodeQueue(new BoundedLongHeap(AdaptiveTermination.CAP_FACTOR * 100),
                                                      NodeQueue.Order.MIN_HEAP);
    private int capSize;
    // Once bestScored is full: the lowest score a newly scored node may have and still be expanded.
    private float expandBar;
    private boolean adaptiveBar;
    private final ScoreTracker.ScoreTrackerFactory scoreTrackerFactory;

    private int visitedCount;
    private int expandedCount;
    private int expandedCountBaseLayer;

    /**
     * Creates a new graph searcher from the given GraphIndex
     */
    public GraphSearcher(GraphIndex graph) {
        this(graph, graph.getView(), graph.similarityFunction());
    }

    /**
     * Creates a new graph searcher from the given GraphIndex.View
     */
    protected GraphSearcher(GraphIndex.View view) {
        this(null, view, view instanceof GraphIndex.ScoringView
                ? ((GraphIndex.ScoringView) view).similarityFunction() : null);
    }

    private GraphSearcher(GraphIndex graph, GraphIndex.View view, VectorSimilarityFunction similarity) {
        this.graph = graph;
        this.similarity = similarity;
        this.view = view;
        this.candidates = new NodeQueue(new GrowableLongHeap(100), NodeQueue.Order.MAX_HEAP);
        this.evictedResults = new NodesUnsorted(100);
        this.deferredCandidates = new NodesUnsorted(100);
        this.approximateResults = new NodeQueue(new BoundedLongHeap(100), NodeQueue.Order.MIN_HEAP);
        this.rerankedResults = new NodeQueue(new BoundedLongHeap(100), NodeQueue.Order.MIN_HEAP);
        this.visited = new IntHashSet();
        this.visitedMarker = visited::add;

        this.pruneSearch = false;
        this.scoreTrackerFactory = new ScoreTracker.ScoreTrackerFactory();
    }

    protected int getVisitedCount() {
        return visitedCount;
    }

    protected int getExpandedCount() {
        return expandedCount;
    }

    protected int getExpandedCountBaseLayer() {
        return expandedCountBaseLayer;
    }

    private void initializeScoreProvider(SearchScoreProvider scoreProvider) {
        if (this.scoreProvider != null && this.scoreProvider != scoreProvider) {
            this.scoreProvider.release(); // the previous search can no longer be resumed
        }
        checkNotReleased(scoreProvider);
        this.scoreProvider = scoreProvider;
        if (scoreProvider.reranker() == null) {
            cachingReranker = null;
            return;
        }

        cachingReranker = new CachingReranker(scoreProvider);
    }

    // Once per search or resume: a function whose search ended has given back its scratch, so fail here with the cause
    // rather than mid-search with a NullPointerException.
    private static void checkNotReleased(SearchScoreProvider scoreProvider) {
        ScoreFunction.ExactScoreFunction reranker = scoreProvider.reranker();
        if (scoreProvider.scoreFunction().isReleased() || (reranker != null && reranker.isReleased())) {
            throw new IllegalStateException("A score function was used after its search ended; "
                                            + "create new score functions for each search");
        }
    }

    public GraphIndex.View getView() {
        return view;
    }

    /**
     * Exposes the internal approximate-results queue populated by the most recent
     * {@link #searchOneLayer} call. Intended for cross-package internal use (e.g. graph
     * compaction); not part of the stable public API.
     */
    public NodeQueue approximateResults() {
        return approximateResults;
    }

    /**
     * @deprecated TopK and filtered graph-search pruning is disabled because the
     * existing heuristic can reduce recall and has not shown reliable production
     * value. This method is retained for API compatibility and has no effect.
     *
     * Threshold searches, where {@code threshold > 0}, continue to use their
     * legacy threshold early-termination behavior that disregards this setting.
     */
    @Deprecated
    public void usePruning(boolean usage) {
        pruneSearch = false;
    }

    /** For tests: whether layer searches defer candidates they can no longer expand (the default). */
    void boundCandidates(boolean enabled) {
        this.boundCandidates = enabled;
    }

    /**
     * Experimental: enable or disable adaptive stopping for top-K searches whose score providers name their similarity
     * function ({@link SearchScoreProvider#adaptiveSimilarity}) or whose score functions require it; the distance is
     * the index's similarity when the index knows it. Disabled by default. A
     * search that stops adaptively expands at least what the standard rule would and at most what a standard search
     * with twice the beam would. With compressed scores and reranking, raising the overquery has so far given more
     * recall at the same throughput.
     */
    @Experimental
    public void useAdaptiveTermination(boolean enabled) {
        adaptiveTerminationEnabled = enabled;
    }

    /**
     * As {@link #useAdaptiveTermination(boolean)}, with {@code gamma} the relative margin on the metric distance: a
     * search stops when the best unexpanded candidate is more than {@code 1 + gamma} times as far from the query as
     * the k-th best result found. The default is about 0.005.
     */
    @Experimental
    public void useAdaptiveTermination(boolean enabled, float gamma) {
        AdaptiveTermination.validateGamma(gamma);
        adaptiveTerminationEnabled = enabled;
        adaptiveTerminationGamma = gamma;
    }

    /**
     * Searches for the {@code topK} nodes nearest {@code queryVector}, scoring with the vectors the graph
     * itself stores, so no score provider has to be built. For a graph with fused PQ or fused ASH codes, the search
     * traverses with those and reranks the best {@code rerankK} candidates with the stored vectors (inline
     * or NVQ); otherwise every candidate is scored with the stored vectors, and {@code rerankK} only widens
     * the search. To choose the scoring yourself, use
     * {@link #search(SearchScoreProvider, int, int, float, float, Bits)}.
     * <p>
     * Requires a graph that stores its vectors, such as an {@code OnDiskGraphIndex} written with inline or
     * NVQ vectors. An in-memory graph doesn't: search it with a {@link SearchScoreProvider}, or with
     * {@link #search(VectorFloat, int, RandomAccessVectorValues, VectorSimilarityFunction, GraphIndex, Bits)}.
     *
     * @param rerankK how many candidates to collect before keeping the best {@code topK}; at least
     *                {@code topK}
     * @param acceptOrds which nodes are acceptable results; {@link Bits#ALL} for all
     * @throws IllegalStateException if the graph doesn't store its vectors
     * @throws UnsupportedOperationException if the graph stores its vectors only as separated features
     *         ({@code SEPARATED_VECTORS} or {@code SEPARATED_NVQ}), which its view can't rerank with; search
     *         those with a {@link SearchScoreProvider}
     * @deprecated For a graph that records its similarity function (on-disk format version 7 and later, or opened with one), use
     * {@link #search(VectorFloat, int, int, Bits)}, which scores by that function, so a search can't use one the
     * graph wasn't built for. This method still works on every graph, and is the way to search a file written before
     * version 7; when {@code similarityFunction} differs from the recorded one it logs a warning, once per graph,
     * and searches by {@code similarityFunction}.
     */
    @Deprecated
    public SearchResult search(VectorFloat<?> queryVector,
                               int topK,
                               int rerankK,
                               VectorSimilarityFunction similarityFunction,
                               Bits acceptOrds) {
        // NEGATIVE_INFINITY, not 0.0f: DOT_PRODUCT scores of non-unit vectors can be negative
        return searchStoredVectors(queryVector, topK, rerankK, similarityFunction, Float.NEGATIVE_INFINITY, acceptOrds);
    }

    /**
     * Searches for the {@code topK} nodes nearest {@code queryVector} by the similarity function the graph records,
     * scoring with the vectors and codes the graph itself stores, as
     * {@link #search(VectorFloat, int, int, VectorSimilarityFunction, Bits)} does with a function the caller passes.
     * No function is passed, so a search can't use one the graph wasn't built for.
     * <p>
     * No score threshold applies: every candidate is kept whatever its score, as unclamped scores (such as a
     * streaming ASH index's dot products) can be below zero.
     * <p>
     * The function is read from the graph this searcher was created for; a searcher created from a view, or pointed
     * by {@link #setView} at another graph's view, searches by that first graph's function.
     *
     * @param rerankK    how many candidates to collect before keeping the best {@code topK}; at least {@code topK}
     * @param acceptOrds which nodes are acceptable results; {@link Bits#ALL} for all
     * @throws IllegalStateException if this searcher was created from a view rather than a graph, if the graph
     *         records no similarity function (an on-disk graph written before format version 7 and opened without one, or an in-memory graph
     *         built with a custom score provider), or if it doesn't store its vectors; search those with
     *         {@link #search(VectorFloat, int, int, VectorSimilarityFunction, Bits)} or a {@link SearchScoreProvider}
     * @throws UnsupportedOperationException if the graph stores its vectors only as separated features, as for
     *         {@link #search(VectorFloat, int, int, VectorSimilarityFunction, Bits)}
     */
    @Override
    public SearchResult search(VectorFloat<?> queryVector, int topK, int rerankK, Bits acceptOrds) {
        if (graph == null) {
            throw new IllegalStateException("This searcher was created from a view, so it has no graph to read a "
                    + "similarity function from; create it from the graph, or pass the function");
        }
        var similarityFunction = graph.similarityFunction();
        if (similarityFunction == null) {
            throw new IllegalStateException("The graph records no similarity function; search it with an explicit "
                    + "function or a SearchScoreProvider");
        }
        return searchStoredVectors(queryVector, topK, rerankK, similarityFunction, Float.NEGATIVE_INFINITY, acceptOrds);
    }

    /** A search scored with the graph's stored vectors and codes; {@code floor} is the threshold and rerank floor. */
    private SearchResult searchStoredVectors(VectorFloat<?> queryVector, int topK, int rerankK,
                                             VectorSimilarityFunction similarityFunction, float floor,
                                             Bits acceptOrds) {
        if (!(view instanceof GraphIndex.ScoringView)) {
            throw new IllegalStateException("This graph doesn't store its vectors, so it can't score a query on its own; "
                    + "search with a SearchScoreProvider, or with search(query, topK, vectors, similarityFunction, graph, acceptOrds)");
        }
        var scoringView = (GraphIndex.ScoringView) view;
        // With fused PQ, approximateScoreFunctionFor creates its own reranker internally, so each query creates
        // two (for NVQ, each precomputes per-query state). Callers building the score provider by hand do the
        // same today; sharing one would need a ScoringView API change. A possible later optimization.
        var reranker = scoringView.rerankerFor(queryVector, similarityFunction);
        SearchScoreProvider ssp = scoringView.hasApproximateScores()
                ? new DefaultSearchScoreProvider(scoringView.approximateScoreFunctionFor(queryVector, similarityFunction), reranker)
                : new DefaultSearchScoreProvider(reranker);
        return search(ssp, topK, rerankK, floor, floor, acceptOrds);
    }

    /**
     * Convenience function for simple one-off searches.  It is caller's responsibility to make sure that it
     * is the unique owner of the vectors instance passed in here. If the graph records a similarity function other
     * than {@code similarityFunction}, the search uses {@code similarityFunction} and logs a warning, once per process.
     */
    public static SearchResult search(VectorFloat<?> queryVector, int topK, RandomAccessVectorValues vectors, VectorSimilarityFunction similarityFunction, GraphIndex graph, Bits acceptOrds) {
        warnIfNotRecorded(graph, similarityFunction);
        try (var searcher = new GraphSearcher(graph)) {
            var ssp = DefaultSearchScoreProvider.exact(queryVector, similarityFunction, vectors);
            return searcher.search(ssp, topK, acceptOrds);
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    /**
     * Convenience function for simple one-off searches.  It is caller's responsibility to make sure that it
     * is the unique owner of the vectors instance passed in here. If the graph records a similarity function other
     * than {@code similarityFunction}, the search uses {@code similarityFunction} and logs a warning, once per process.
     */
    public static SearchResult search(VectorFloat<?> queryVector, int topK, int rerankK, RandomAccessVectorValues vectors, VectorSimilarityFunction similarityFunction, GraphIndex graph, Bits acceptOrds) {
        warnIfNotRecorded(graph, similarityFunction);
        try (var searcher = new GraphSearcher(graph)) {
            var ssp = DefaultSearchScoreProvider.exact(queryVector, similarityFunction, vectors);
            // NEGATIVE_INFINITY, not 0.0f: DOT_PRODUCT scores of non-unit vectors can be negative
            return searcher.search(ssp, topK, rerankK, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, acceptOrds);
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    /** Logs, once per process, a one-off search by a function other than the one {@code graph} records. */
    private static void warnIfNotRecorded(GraphIndex graph, VectorSimilarityFunction similarityFunction) {
        var recorded = graph.similarityFunction();
        if (recorded != null && recorded != similarityFunction && !oneOffMismatchLogged.getAndSet(true)) {
            logger.warn("The graph records {} similarity but is being searched by {}; its scores use {}. "
                    + "Logged once per process.", recorded, similarityFunction, similarityFunction);
        }
    }

    /**
     * As {@link #search(VectorFloat, int, RandomAccessVectorValues, VectorSimilarityFunction, GraphIndex,
     * Bits)}, scoring by the index's own similarity.
     *
     * @throws IllegalStateException when the index's similarity is unknown
     */
    public static SearchResult search(VectorFloat<?> queryVector, int topK, RandomAccessVectorValues vectors, GraphIndex graph, Bits acceptOrds) {
        return search(queryVector, topK, vectors, knownSimilarity(graph), graph, acceptOrds);
    }

    /**
     * As {@link #search(VectorFloat, int, int, RandomAccessVectorValues, VectorSimilarityFunction,
     * GraphIndex, Bits)}, scoring by the index's own similarity.
     *
     * @throws IllegalStateException when the index's similarity is unknown
     */
    public static SearchResult search(VectorFloat<?> queryVector, int topK, int rerankK, RandomAccessVectorValues vectors, GraphIndex graph, Bits acceptOrds) {
        return search(queryVector, topK, rerankK, vectors, knownSimilarity(graph), graph, acceptOrds);
    }

    private static VectorSimilarityFunction knownSimilarity(GraphIndex graph) {
        if (graph.similarityFunction() == null) {
            throw new IllegalStateException("The index's similarity is unknown: an index written before version 7"
                    + " takes it when it is opened");
        }
        return graph.similarityFunction();
    }

    /**
     * Sets the view of the graph to be used by the searcher.
     * <p>
     * This method should be used when the searcher operates over a view whose contents might not reflect all changes
     * to the underlying graph, such as {@link OnHeapGraphIndex.ConcurrentGraphIndexView}. This is an optimization over
     * creating a new graph searcher with every update to the view.
     *
     * @param view the new view
     */
    public void setView(GraphIndex.View view) {
        this.view = view;
        expandedEvicted.clear();
        evictedExpandedOnView = false;
    }

    /**
     * Call GraphSearcher constructor instead
     */
    @Deprecated
    public static class Builder {
        private final GraphIndex.View view;

        public Builder(GraphIndex.View view) {
            this.view = view;
        }

        public Builder withConcurrentUpdates() {
            return this;
        }

        public GraphSearcher build() {
            return new GraphSearcher(view);
        }
    }

    /**
     * @param scoreProvider   provides functions to return the similarity of a given node to the query vector
     * @param topK            the number of results to look for. With threshold=Float.NEGATIVE_INFINITY, the search will
     *                        continue until at least `topK` results have been found, or until the entire graph has been
     *                        searched.
     * @param rerankK         the number of (approximately-scored) results to rerank before returning the best `topK`.
     * @param threshold       the minimum similarity to accept; Float.NEGATIVE_INFINITY accepts every node. 0 does too
     *                        for EUCLIDEAN and COSINE, whose exact scores are in [0, 1], but not for DOT_PRODUCT on
     *                        vectors that are not unit length, whose scores are unbounded. May be used with a large
     *                        topK to find (approximately) all nodes above the given threshold.
     *                        If threshold > 0 then the search will stop when it is probabilistically unlikely
     *                        to find more nodes above the threshold, even if `topK` results have not yet been found.
     *                        `resume(additionalK, rerankK)` keeps it.
     * @param rerankFloor     (Experimental!) Candidates whose approximate similarity is at least this value
     *                        will be reranked with the exact score (which requires loading a high-res vector from disk)
     *                        and included in the final results.  (Potentially leaving fewer than topK entries
     *                        in the results.)  Other candidates will be discarded, but will be potentially
     *                        resurfaced if `resume` is called.  This is intended for use when combining results
     *                        from multiple indexes. Float.NEGATIVE_INFINITY reranks every candidate.
     * @param acceptOrds      a Bits instance indicating which nodes are acceptable results.
     *                        If {@link Bits#ALL}, all nodes are acceptable.
     *                        It is caller's responsibility to ensure that there are enough acceptable nodes
     *                        that we don't search the entire graph trying to satisfy topK.
     * @return a SearchResult containing the topK results and the number of nodes visited during the search.
     * The search owns {@code scoreProvider} until it ends ({@link #endSearch}, the next search with another provider,
     * or {@link #close}); its score functions must not be used after that, and a search or resume started with one
     * throws {@link IllegalStateException}. A search and its resumes must run on the thread that started it.
     */
    @Experimental
    public SearchResult search(SearchScoreProvider scoreProvider,
                               int topK,
                               int rerankK,
                               float threshold,
                               float rerankFloor,
                               Bits acceptOrds)
    {
        NodeAtLevel entry = view.entryNode();
        if (acceptOrds == null) {
            throw new IllegalArgumentException("Use MatchAllBits to indicate that all ordinals are accepted, instead of null");
        }
        if (rerankK < topK) {
            throw new IllegalArgumentException(String.format("rerankK %d must be >= topK %d", rerankK, topK));
        }

        if (entry == null || topK == 0) {
            return new SearchResult(new SearchResult.NodeScore[0], 0, 0, 0, 0, Float.POSITIVE_INFINITY);
        }

        checkScoreProvider(scoreProvider);
        internalSearch(scoreProvider, entry, topK, rerankK, threshold, acceptOrds);
        return reranking(topK, rerankK, rerankFloor);
    }

    /**
     * Performs a search, leaving the results in the internal member variable approximateResults.
     * It does not perform reranking.
     *
     * @param scoreProvider   provides functions to return the similarity of a given node to the query vector
     * @param entry           the entry point to the graph. Assumed to be not null.
     * @param topK            the number of results to look for. With threshold=Float.NEGATIVE_INFINITY, the search will
     *                        continue until at least `topK` results have been found, or until the entire graph has
     *                        been searched.
     * @param rerankK         the number of (approximately-scored) results to rerank before returning the best `topK`.
     * @param threshold       the minimum similarity to accept; Float.NEGATIVE_INFINITY accepts every node. 0 does too
     *                        for EUCLIDEAN and COSINE, whose exact scores are in [0, 1], but not for DOT_PRODUCT on
     *                        vectors that are not unit length, whose scores are unbounded. May be used with a large
     *                        topK to find (approximately) all nodes above the given threshold.
     *                        If threshold > 0 then the search will stop when it is probabilistically unlikely
     *                        to find more nodes above the threshold, even if `topK` results have not yet been found.
     *                        `resume(additionalK, rerankK)` keeps it.
     * @param acceptOrds      a Bits instance indicating which nodes are acceptable results.
     *                        If {@link Bits#ALL}, all nodes are acceptable.
     *                        It is caller's responsibility to ensure that there are enough acceptable nodes
     *                        that we don't search the entire graph trying to satisfy topK.
     */
    protected void internalSearch(SearchScoreProvider scoreProvider,
                                  NodeAtLevel entry,
                                  int topK,
                                  int rerankK,
                                  float threshold,
                                  Bits acceptOrds)
    {
        initializeInternal(scoreProvider, entry, acceptOrds);

        // Move downward from entry.level to 1
        for (int lvl = entry.level; lvl > 0; lvl--) {
            // Search this layer with minimal parameters since we just want the best candidate.
            // Threshold must be NEGATIVE_INFINITY, not 0.0f: 0.0f is only a valid "accept everything"
            // floor for similarity functions bounded to (0, 1] (COSINE, EUCLIDEAN). DOT_PRODUCT with
            // non-unit-normalized vectors can legitimately score below 0, and a 0.0f floor here would
            // silently discard the only reachable candidate(s) in a hierarchy layer, leaving
            // approximateResults empty and tripping the assertion below.
            searchOneLayer(scoreProvider, 1, Float.NEGATIVE_INFINITY, lvl, Bits.ALL);
            assert approximateResults.size() == 1 : approximateResults.size();
            setEntryPointsFromPreviousLayer();
        }

        // Now do the main search at layer 0
        searchLayer0(topK, rerankK, threshold);
    }

    /**
     * @param scoreProvider   provides functions to return the similarity of a given node to the query vector
     * @param topK            the number of results to look for. With threshold=Float.NEGATIVE_INFINITY, the search will
     *                        continue until at least `topK` results have been found, or until the entire graph has
     *                        been searched.
     * @param threshold       the minimum similarity to accept; Float.NEGATIVE_INFINITY accepts every node. 0 does too
     *                        for EUCLIDEAN and COSINE, whose exact scores are in [0, 1], but not for DOT_PRODUCT on
     *                        vectors that are not unit length, whose scores are unbounded. May be used with a large
     *                        topK to find (approximately) all nodes above the given threshold.
     *                        If threshold > 0 then the search will stop when it is probabilistically unlikely
     *                        to find more nodes above the threshold, even if `topK` results have not yet been found.
     *                        `resume(additionalK, rerankK)` keeps it.
     * @param acceptOrds      a Bits instance indicating which nodes are acceptable results.
     *                        If {@link Bits#ALL}, all nodes are acceptable.
     *                        It is caller's responsibility to ensure that there are enough acceptable nodes
     *                        that we don't search the entire graph trying to satisfy topK.
     * @return a SearchResult containing the topK results and the number of nodes visited during the search.
     */
    public SearchResult search(SearchScoreProvider scoreProvider,
                               int topK,
                               float threshold,
                               Bits acceptOrds) {
        // a rerank floor of NEGATIVE_INFINITY, not 0.0f: DOT_PRODUCT scores of non-unit vectors can be negative
        return search(scoreProvider, topK, topK, threshold, Float.NEGATIVE_INFINITY, acceptOrds);
    }


    /**
     * @param scoreProvider   provides functions to return the similarity of a given node to the query vector
     * @param topK            the number of results to look for. With threshold=Float.NEGATIVE_INFINITY, the search will
     *                        continue until at least `topK` results have been found, or until the entire graph has
     *                        been searched.
     * @param acceptOrds      a Bits instance indicating which nodes are acceptable results.
     *                        If {@link Bits#ALL}, all nodes are acceptable.
     *                        It is caller's responsibility to ensure that there are enough acceptable nodes
     *                        that we don't search the entire graph trying to satisfy topK.
     * @return a SearchResult containing the topK results and the number of nodes visited during the search.
     */
    public SearchResult search(SearchScoreProvider scoreProvider,
                               int topK,
                               Bits acceptOrds)
    {
        return search(scoreProvider, topK, Float.NEGATIVE_INFINITY, acceptOrds);
    }

    @Experimental
    public void setEntryPointsFromPreviousLayer() {
        // push the candidates seen so far back onto the queue for the next layer
        // at worst we save recomputing the similarity; at best we might connect to a more distant cluster
        approximateResults.foreach(candidates::push);
        evictedResults.foreach(candidates::push);
        evictedResults.clear();
        approximateResults.clear();
    }

    @Experimental
    public void initializeInternal(SearchScoreProvider scoreProvider, NodeAtLevel entry, Bits rawAcceptOrds) {
        // save search parameters for potential later resume
        initializeScoreProvider(scoreProvider);
        this.acceptOrds = Bits.intersectionOf(rawAcceptOrds, view.liveNodes());
        this.resumeThreshold = Float.NEGATIVE_INFINITY;

        // reset the scratch data structures
        approximateResults.clear();
        evictedResults.clear();
        expandedEvicted.clear();
        evictedExpandedOnView = false;
        deferredCandidates.clear();
        candidates.clear();
        visited.clear();

        // Start with entry point
        float score = scoreProvider.scoreFunction().similarityTo(entry.node);
        visited.add(entry.node);
        candidates.push(entry.node, score);

        visitedCount = 0;
        expandedCount = 0;
        expandedCountBaseLayer = 0;
    }

    private boolean stopSearch(NodeQueue localCandidates, ScoreTracker scoreTracker, int rerankK,
                               float threshold, boolean adaptive) {
        if (adaptive && approximateResults.size() >= rerankK) {
            var decision = adaptiveTermination.shouldTerminate(localCandidates.topScore(), bestScored);
            if (decision == AdaptiveTermination.Decision.CONTINUE) return false;
            // A candidate among the best scored nodes is still expanded.
            if (decision == AdaptiveTermination.Decision.TERMINATE)
                return localCandidates.topScore() < bestScored.topScore();
        }
        if (approximateResults.size() >= rerankK
                && localCandidates.topScore() < approximateResults.topScore()) return true;
        return threshold > 0 && scoreTracker.shouldStop();
    }

    /**
     * Performs a single-layer ANN search, expanding from the given candidates queue.
     *
     * @param scoreProvider       the current query's scoring/approximation logic
     * @param rerankK             how many results to over-query for approximate ranking
     * @param threshold           similarity threshold, or Float.NEGATIVE_INFINITY if none
     * @param level               which layer to search
     *                            <p>
     *                            Modifies the internal search state.
     *                            When it's done, `approximateResults` contains the best `rerankK` results found at the given layer.
     * @param acceptOrdsThisLayer a Bits instance indicating which nodes are acceptable results.
     *                            If {@link Bits#ALL}, all nodes are acceptable.
     *                            It is caller's responsibility to ensure that there are enough acceptable nodes
     *                            that we don't search the entire graph trying to satisfy topK.
     */
    // Since Astra / Cassandra's usage drives the design decisions here, it's worth being explicit
    // about how that works and why.
    //
    // Astra breaks logical indexes up across multiple physical OnDiskGraphIndex pieces, one per sstable.
    // Each of these pieces is searched independently, and the results are combined.  To avoid doing
    // more work than necessary, Astra assumes that each physical ODGI will contribute responses
    // to the final result in proportion to its size, and only asks for that many results in the initial
    // search.  If this assumption is incorrect, or if the rows found turn out to be deleted or overwritten
    // by later requests (which will be in a different sstable), Astra wants a lightweight way to resume
    // the search where it was left off to get more results.
    //
    // Because Astra uses a nonlinear overquerying strategy (i.e. rerankK will be larger in proportion to
    // topK for small values of topK than for large), it's especially important to avoid reranking more
    // results than necessary.  Thus, Astra will look at the worstApproximateInTopK value from the first
    // ODGI, and use that as the rerankFloor for the next.  Thus, rerankFloor helps avoid believed-to-be-
    // unnecessary work in the initial search, but if the caller needs to resume() then that belief was
    // incorrect and is discarded, and there is no reason to pass a rerankFloor parameter to resume().
    //
    // Finally: resume() also drives the use of CachingReranker.
    @Experimental
    public void searchOneLayer(SearchScoreProvider scoreProvider,
                        int rerankK,
                        float threshold,
                        int level,
                        Bits acceptOrdsThisLayer)
    {
        try {
            assert approximateResults.size() == 0; // should be cleared by setEntryPointsFromPreviousLayer
            approximateResults.setMaxSize(rerankK);
            // When enabled, ASH score functions stop adaptively whatever provider wraps them. Only top-K searches
            // (threshold <= 0, such as the NEGATIVE_INFINITY dot product needs) stop adaptively; threshold searches
            // keep their own early termination.
            boolean adaptive = adaptiveTerminationEnabled && level == 0 && threshold <= 0.0f && rerankK > 0
                    && startAdaptiveTermination(scoreProvider, rerankK);
            // Bounded candidates: a scored node is expanded only while it ranks among the best rerankK accepted
            // nodes scored so far (or, adaptively, within the cutoff of the rerankK-th), and that bar only rises.
            // So a node that misses it when scored can never be expanded by this layer search: it is deferred
            // instead of entering the candidate heap. Threshold searches keep every candidate.
            boolean bounded = boundCandidates && threshold <= 0.0f && rerankK > 0;
            boolean trackBest = bounded || adaptive;
            deferredCandidates.foreach(candidates::push);
            deferredCandidates.clear();
            bestScored.clear();
            capScored.clear();
            capSize = AdaptiveTermination.CAP_FACTOR * rerankK;
            if (adaptive) capScored.setMaxSize(capSize);
            expandBar = Float.NEGATIVE_INFINITY;
            adaptiveBar = adaptive;
            // Resolved once per layer so the per-neighbor path does not read shared objects (Bits.ALL, the
            // no-op tracker), and visits are counted locally rather than in a searcher field; this avoids
            // false sharing between concurrent searchers.
            boolean acceptAll = acceptOrdsThisLayer instanceof Bits.MatchAllBits;
            if (trackBest) {
                bestScored.setMaxSize(rerankK);
                candidates.foreach((node, score) -> {
                    if ((acceptAll || acceptOrdsThisLayer.get(node)) && score >= threshold) offerScored(node, score, rerankK);
                });
            }

            // TopK and filtered pruning are disabled. Threshold searches retain their
            // legacy threshold early-termination path inside ScoreTrackerFactory.
            var scoreTracker = scoreTrackerFactory.getScoreTracker(false, rerankK, threshold);
            boolean tracking = !(scoreTracker instanceof ScoreTracker.NoOpTracker);

            var scoreFunction = scoreProvider.scoreFunction();
            int visits = 0;
            // the skip set does not change during a layer search
            boolean skipExpanded = !expandedEvicted.isEmpty();
            // the main search loop
            while (candidates.size() > 0) {
                if (stopSearch(candidates, scoreTracker, rerankK, threshold, adaptive)) {
                    break;
                }

                // process the top candidate
                float topCandidateScore = candidates.topScore();
                int topCandidateNode = candidates.pop();
                if ((acceptAll || acceptOrdsThisLayer.get(topCandidateNode)) && topCandidateScore >= threshold) {
                    addTopCandidate(topCandidateNode, topCandidateScore, rerankK);
                }

                // skip edge loading if we've found a local maximum and we have enough results
                if (tracking && scoreTracker.shouldStop() && candidates.size() >= rerankK - approximateResults.size()) {
                    continue;
                }

                // a node this search already expanded has no unvisited neighbors left to score
                if (skipExpanded && expandedEvicted.contains(topCandidateNode)) {
                    continue;
                }

                if (level == 0) {
                    expandedCountBaseLayer++;
                }
                expandedCount++;

                // Score the neighbors of the top candidate and add them to the queue. The view only collects the
                // scores; they are handled here, in this method's compiled code, not in a callback whose inlining
                // into the view depends on the order in which the JIT compiles the two.
                scoredNeighbors.clear();
                view.processNeighbors(level, topCandidateNode, scoreFunction, visitedMarker, collectScored);
                int count = scoredNeighbors.size();
                int[] nodes = scoredNeighbors.node;
                float[] scores = scoredNeighbors.score;
                visits += count;
                for (int i = 0; i < count; i++) {
                    int node2 = nodes[i];
                    float score = scores[i];
                    if (tracking) scoreTracker.track(score);
                    if (trackBest && (acceptAll || acceptOrdsThisLayer.get(node2)) && score >= threshold) {
                        offerScored(node2, score, rerankK);
                    }
                    if (bounded && !mayExpand(score, rerankK)) {
                        deferredCandidates.add(node2, score);
                        continue;
                    }
                    candidates.push(node2, score);
                }
            }
            visitedCount += visits;
        } catch (Throwable t) {
            // clear scratch structures if terminated via throwable, as they may not have been drained
            approximateResults.clear();
            throw t;
        }
    }

    private void searchLayer0(int topK, int rerankK, float threshold) {
        // A node evicted by the last call was expanded earlier, unless that call's threshold let its score tracker
        // skip expansions. On a view whose neighbor lists cannot change, expanding it again scores nothing.
        // The call must also have completed on this view (see evictedExpandedOnView).
        if (evictedExpandedOnView && evictedResults.size() > 0 && resumeThreshold <= 0 && view.neighborsAreFixed()) {
            for (int i = 0; i < evictedResults.size(); i++) {
                expandedEvicted.add(evictedResults.node[i]);
            }
        }
        resumeThreshold = threshold;
        // rR is persistent to save on allocations
        rerankedResults.clear();
        rerankedResults.setMaxSize(topK);

        // add evicted results from the last call back to the candidates
        evictedResults.foreach(candidates::push);
        evictedResults.clear();

        evictedExpandedOnView = false;
        searchOneLayer(scoreProvider, rerankK, threshold, 0, acceptOrds);
        evictedExpandedOnView = true;
    }

    SearchResult reranking(int topK, int rerankK, float rerankFloor) {
        // rerank results
        assert approximateResults.size() <= rerankK;
        NodeQueue popFromQueue;
        float worstApproximateInTopK;
        int reranked;
        if (cachingReranker == null) {
            // save the worst candidates in evictedResults for potential resume()
            while (approximateResults.size() > topK) {
                var nScore = approximateResults.topScore();
                var n = approximateResults.pop();
                evictedResults.add(n, nScore);
            }

            reranked = 0;
            worstApproximateInTopK = Float.POSITIVE_INFINITY;
            popFromQueue = approximateResults;
        } else {
            int oldReranked = cachingReranker.getRerankCalls();
            worstApproximateInTopK = approximateResults.rerank(topK, cachingReranker, rerankFloor, rerankedResults, evictedResults);
            reranked = cachingReranker.getRerankCalls() - oldReranked;
            approximateResults.clear();
            popFromQueue = rerankedResults;
        }
        // pop the top K results from the results queue, which has the worst candidates at the top
        assert popFromQueue.size() <= topK;
        var nodes = new SearchResult.NodeScore[popFromQueue.size()];
        for (int i = nodes.length - 1; i >= 0; i--) {
            var nScore = popFromQueue.topScore();
            var n = popFromQueue.pop();
            nodes[i] = new SearchResult.NodeScore(n, nScore);
        }
        // that should be everything
        assert popFromQueue.size() == 0;

        return new SearchResult(nodes, visitedCount, expandedCount, expandedCountBaseLayer, reranked, worstApproximateInTopK);
    }

    SearchResult resume(int topK, int rerankK, float threshold, float rerankFloor) {
        if (scoreProvider == null) {
            throw new IllegalStateException("No search to resume: none was started, or it was ended");
        }
        checkNotReleased(scoreProvider);
        if (topK == 0) {
            return new SearchResult(new SearchResult.NodeScore[0], 0, 0, 0, 0, Float.POSITIVE_INFINITY);
        }
        searchLayer0(topK, rerankK, threshold);
        return reranking(topK, rerankK, rerankFloor);
    }

    /**
     * Keeps {@code node} if it is among the best {@code rerankK} accepted nodes scored so far, and raises the
     * expansion bar when the rerankK-th best score rises.
     */
    private void offerScored(int node, float score, int rerankK) {
        // Every score above the best so far passes through here, so adaptive stopping sees the highest score found.
        boolean changed = false;
        if (adaptiveBar && (capScored.size() < capSize || score > capScored.topScore())) {
            capScored.push(node, score);
            changed = true;
        }
        if (bestScored.size() < rerankK || score > bestScored.topScore()) {
            bestScored.push(node, score);
            if (adaptiveBar) adaptiveTermination.observe(score);
            changed = true;
        }
        // The bar depends on both the rerankK-th best and the cap, so it is refreshed when either moves.
        if (changed && bestScored.size() == rerankK) updateExpandBar();
    }

    /**
     * Prepares adaptive stopping for this layer search when the provider asks for it, or its score function requires
     * it (scoring by the function's own similarity), and the rule can read the scores as distances; otherwise the
     * standard rule decides.
     */
    private boolean startAdaptiveTermination(SearchScoreProvider scoreProvider, int rerankK) {
        var scoreFunction = scoreProvider.scoreFunction();
        var named = scoreProvider.adaptiveSimilarity();
        if (named == null && scoreFunction.requiresAdaptiveTermination()) {
            named = scoreFunction.similarityFunction();
        }
        if (named == null) return false;
        // The distance is the one the scores are by, which may differ from the index's (see checkScoreProvider).
        float bound = named == VectorSimilarityFunction.DOT_PRODUCT ? scoreProvider.dotProductBound() : Float.NaN;
        return adaptiveTermination.reset(rerankK, adaptiveTerminationGamma, named, bound);
    }

    /**
     * Logs a warning, once per process, when a score provider names a similarity other than the index's. The search
     * proceeds by the provider's: some mismatches are deliberate, such as COSINE over a DOT_PRODUCT graph of unit
     * vectors. Searches that take no score provider score by the index's own similarity.
     */
    private void checkScoreProvider(SearchScoreProvider scoreProvider) {
        if (similarity == null) return;
        var named = scoreProvider.adaptiveSimilarity();
        if (named == null) named = scoreProvider.scoreFunction().similarityFunction();
        if (named != null && named != similarity && !providerMismatchLogged.getAndSet(true)) {
            logger.warn("The index's similarity is {} but the search scores by {}; its scores use {}. "
                    + "Logged once per process.", similarity, named, named);
        }
    }

    /** The rerankK-th best score, or adaptively the lowest score within its cutoff and the cap, whichever is lower. */
    private void updateExpandBar() {
        float kth = bestScored.topScore();
        if (adaptiveBar && capScored.size() >= capSize) {
            adaptiveTermination.raiseCap(capScored.topScore());
        }
        expandBar = adaptiveBar ? Math.min(kth, adaptiveTermination.lowestContinuableScore(kth)) : kth;
    }

    /** Whether a node just scored can still be expanded by the current layer search; see searchOneLayer. */
    private boolean mayExpand(float score, int rerankK) {
        // A NaN score compares false against every bar, as it does in the stopping rule, so it is kept.
        return bestScored.size() < rerankK || !(score < expandBar);
    }

    private void addTopCandidate(int topCandidateNode, float topCandidateScore, int rerankK) {
        // add the new node to the results queue, and any evicted node to evictedResults in case we resume later
        // (push() can't tell us what node was evicted when the queue was already full, so we examine that manually)
        if (approximateResults.size() < rerankK) {
            approximateResults.push(topCandidateNode, topCandidateScore);
        } else if (topCandidateScore > approximateResults.topScore()) {
            int evictedNode = approximateResults.topNode();
            float evictedScore = approximateResults.topScore();
            evictedResults.add(evictedNode, evictedScore);
            approximateResults.push(topCandidateNode, topCandidateScore);
        } else {
            // The score is not above the worst result: a tie, or with adaptive stopping a lower score. The node has
            // left the candidate queue and is marked visited, so keep it for resume(), which could not return it
            // otherwise. (We still check its neighbors.)
            evictedResults.add(topCandidateNode, topCandidateScore);
        }
    }

    /**
     * Experimental!
     * <p>
     * Resume the previous search where it left off and search for the best `additionalK` neighbors.
     * The threshold of that search still applies, for every similarity function, so only nodes scoring at least the
     * threshold are returned; its rerankFloor does not.
     * It is NOT valid to call this method before calling
     * `search`, but `resume` may be called as many times as desired once the search is initialized.
     * <p>
     * SearchResult.visitedCount resets with each call to `search` or `resume`.
     */
    @Experimental
    public SearchResult resume(int additionalK, int rerankK) {
        visitedCount = 0;
        expandedCount = 0;
        expandedCountBaseLayer = 0;
        // the rerank floor is NEGATIVE_INFINITY, not 0.0f: DOT_PRODUCT scores of non-unit vectors can be negative
        return resume(additionalK, rerankK, resumeThreshold, Float.NEGATIVE_INFINITY);
    }

    /**
     * Ends the current search: its score functions give back the scratch they borrowed, and it can no longer be
     * resumed. Call it when no more {@link #resume} calls will follow; otherwise the next search or {@link #close}
     * ends it. Ending it on another thread leaves its scratch to the garbage collector. Calling it again does nothing.
     */
    public void endSearch() {
        SearchScoreProvider ended = scoreProvider;
        if (ended == null) return;
        scoreProvider = null;
        cachingReranker = null;
        ended.release();
    }

    /**
     * The heap this searcher keeps between searches: its queues, visited sets and result buffers, which grow to the
     * largest search it has run. The view and a search's score functions are not its own.
     */
    public long ramBytesUsed() {
        return SHALLOW_BYTES + candidates.ramBytesUsed() + approximateResults.ramBytesUsed()
                + rerankedResults.ramBytesUsed() + bestScored.ramBytesUsed() + capScored.ramBytesUsed()
                + evictedResults.ramBytesUsed() + deferredCandidates.ramBytesUsed() + scoredNeighbors.ramBytesUsed()
                + intSetBytes(visited) + intSetBytes(expandedEvicted);
    }

    private static long intSetBytes(IntHashSet set) {
        return INT_SET_BYTES + RamUsageEstimator.sizeOfArray(set.capacity(), Integer.BYTES);
    }

    private static final long SHALLOW_BYTES = RamUsageEstimator.shallowSizeOfInstance(GraphSearcher.class)
            + RamUsageEstimator.shallowSizeOfInstance(AdaptiveTermination.class)
            + RamUsageEstimator.shallowSizeOfInstance(ScoreTracker.ScoreTrackerFactory.class);
    private static final long INT_SET_BYTES = RamUsageEstimator.shallowSizeOfInstance(IntHashSet.class);

    @Override
    public void close() throws IOException {
        endSearch();
        view.close();
    }

    private static class CachingReranker implements ScoreFunction.ExactScoreFunction {
        // this cache never gets cleared out (until a new search reinitializes it),
        // but we expect resume() to be called at most a few times so it's fine
        private final Int2ObjectHashMap<Float> cachedScores;
        private final SearchScoreProvider scoreProvider;
        private int rerankCalls;

        public CachingReranker(SearchScoreProvider scoreProvider) {
            this.scoreProvider = scoreProvider;
            cachedScores = new Int2ObjectHashMap<>();
            rerankCalls = 0;
        }

        @Override
        public float similarityTo(int node2) {
            if (cachedScores.containsKey(node2)) {
                return cachedScores.get(node2);
            }
            rerankCalls++;
            float score = scoreProvider.reranker().similarityTo(node2);
            cachedScores.put(node2, Float.valueOf(score));
            return score;
        }

        public int getRerankCalls() {
            return rerankCalls;
        }
    }
}
