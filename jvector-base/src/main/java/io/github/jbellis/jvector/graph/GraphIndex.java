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

import io.github.jbellis.jvector.api.Index;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.util.Accountable;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.util.List;
import java.util.Objects;

import java.io.Closeable;
import java.io.IOException;

/**
 * Represents a graph-based vector index.  Nodes are represented as ints, and edges are
 * represented as adjacency lists.
 * <p>
 * Mostly this applies to any graph index, but a few methods (e.g. getVector()) are
 * specifically included to support the DiskANN-based design of OnDiskGraphIndex.
 * <p>
 * All methods are threadsafe.  Operations that require persistent state are wrapped
 * in a View that should be created per accessing thread.
 */
public interface GraphIndex extends Index, Accountable {
    /** Marks entry node as absent (fe, empty graph) */
    int ENTRY_NODE_ABSENT = -1;

    /**
     * Optional numerical query preparation, independent of a mutable graph view.
     * Obtain and reuse one preparer per loaded model. Returned preparers and query
     * states belong to the caller; their byte counts exclude shared model weights.
     * The preparer scores by the similarity function the index records, and is empty for an index that records
     * none, or cannot score prepared queries; search those with an explicit function.
     */
    default java.util.Optional<io.github.jbellis.jvector.graph.similarity.QueryPreparer> queryPreparer() {
        return java.util.Optional.empty();
    }

    /** Returns the number of nodes in the graph */
    @Deprecated
    default int size() {
        return size(0);
    }

    /**
     * Get all node ordinals included in the graph. The nodes are NOT guaranteed to be
     * presented in any particular order.
     *
     * @return an iterator over nodes where {@code nextInt} returns the next node.
     */
    NodesIterator getNodes(int level);

    /**
     * Return a View with which to navigate the graph.  Views are not threadsafe -- that is,
     * only one search at a time should be run per View.
     * <p>
     * Additionally, the View represents a point of consistency in the graph, and in-use
     * Views prevent the removal of marked-deleted nodes from graphs that are being
     * concurrently modified.  Thus, it is good (and encouraged) to re-use Views for
     * on-disk, read-only graphs, but for in-memory graphs, it is better to create a new
     * View per search.
     */
    View getView();

    /**
     * Returns a new {@link GraphSearcher} over a fresh {@link #getView()} of this graph. Equivalent to
     * {@code new GraphSearcher(graph)}.
     * <p>
     * Creating a searcher allocates its scratch space (and, for an on-disk graph, a reader), so reuse it
     * for many searches rather than creating one per search. A searcher is not thread-safe: keep one per
     * thread. For an in-memory graph that is still being built, a searcher sees the graph as of its view;
     * call {@link GraphSearcher#setView setView(graph.getView())} before a search to include the nodes
     * added since.
     */
    default GraphSearcher searcher() {
        return new GraphSearcher(this);
    }

    /**
     * @return the maximum number of edges per node across any layer
     */
    int maxDegree();

    List<Integer> maxDegrees();

    /**
     * @return the dimension of the vectors in the graph
     */
    int getDimension();

    /**
     * The similarity the index was built for and is searched with, a property of the index. Null when the index
     * holds int8 vectors (see {@link #byteSimilarityFunction}), or when it is unknown: the graph's score provider did
     * not say, or the index was read from a file that does not record it and opened without it.
     */
    default VectorSimilarityFunction similarityFunction() {
        return null;
    }

    /** The similarity of an index over int8 vectors; null for float vectors, or when it is unknown. */
    default ByteVectorSimilarityFunction byteSimilarityFunction() {
        return null;
    }

    /**
     * @return the first ordinal greater than all node ids in the graph.  Equal to size() in simple cases;
     * May be different from size() if nodes are being added concurrently, or if nodes have been
     * deleted (and cleaned up).
     */
    default int getIdUpperBound() {
        return size();
    }

    /**
     * @return true iff the graph contains the node with the given ordinal id
     */
    default boolean containsNode(int nodeId) {
        return nodeId >= 0 && nodeId < size();
    }

    @Override
    void close() throws IOException;


    /**
     * Returns true if this graph is hierarchical, false otherwise.
     * Note that a graph can be hierarchical even if it has a single layer, i.e., getMaxLevel() == 0.
     * For example, while building a new hierarchical graph, we may temporarily only have nodes at level 0
     * because of the random assignment of nodes to levels.
     */
    boolean isHierarchical();

    /**
     * @return The maximum (coarser) level that contains a vector in the graph.
     */
    int getMaxLevel();

    /**
     * Return the maximum out-degree allowed of the given level.
     * @param level The level of interest
     * @return the maximum out-degree of the given level
     */
    int getDegree(int level);

    /**
     * Returns the average degree computed over nodes in the specified layer.
     *
     * @param level the level of interest.
     * @return the average degree or NaN if no nodes are present.
     */
    double getAverageDegree(int level);

    /**
     * Return the number of vectors/nodes in the given level.
     * @param level The level of interest
     * @return the number of vectors in the given level
     */
    int size(int level);

    /**
     * Receives each neighbor that {@link View#processNeighbors} scores, with its similarity.
     */
    interface NeighborProcessor {
        void process(int friendOrd, float similarity);
    }

    /**
     * Serves as an abstract interface for marking nodes as visited
     */
    @FunctionalInterface
    interface IntMarker {
        /**
         * Marks the node and returns true if it was not marked previously. Returns false otherwise
         */
        boolean mark(int value);
    }

    /**
     * Encapsulates the state of a graph for searching.  Re-usable across search calls,
     * but each thread needs its own.
     */
    interface View extends Closeable {
        /**
         * Iterator over the neighbors of a given node.  Only the most recently instantiated iterator
         * is guaranteed to be valid.
         */
        NodesIterator getNeighborsIterator(int level, int node);

        /**
         * Iterates over the neighbors of a given node if they have not been visited yet.
         * For each non-visited neighbor, it computes its similarity and processes it using the given processor.
         */
        // TODO: replace the per-neighbor callback with a method that fills a caller-supplied NodesUnsorted, so views
        // that score in batches score straight into it; this removes OnHeapGraphIndex.BatchScratch, OnDiskGraphIndex's
        // batch arrays and the copy in GraphSearcher.searchOneLayer.
        void processNeighbors(int level, int node, ScoreFunction scoreFunction, IntMarker visited, NeighborProcessor neighborProcessor);

        /**
         * True when no node's neighbor list can change while this view is open, as for an on-disk graph. A view that
         * wraps another must forward this. GraphSearcher.resume() then skips expanding nodes it has already expanded.
         */
        default boolean neighborsAreFixed() {
            return false;
        }

        /**
         * This method is deprecated as most View usages should not need size.
         * Where they do, they could access the graph.
         * @return the number of nodes in the graph
         */
        @Deprecated
        int size();

        /**
         * @return the node of the graph to start searches at
         */
        NodeAtLevel entryNode();

        /**
         * Return a Bits instance indicating which nodes are live.  The result is undefined for
         * ordinals that do not correspond to nodes in the graph.
         */
        Bits liveNodes();

        /**
         * @return the largest ordinal id in the graph.  May be different from size() if nodes have been deleted.
         */
        default int getIdUpperBound() {
            return size();
        }

        /**
         * Whether the given node is present in the given layer of the graph.
         */
        boolean contains(int level, int node);
    }

    /**
     * A View that knows how to compute scores against a query vector.  (This is all Views
     * except for OnHeapGraphIndex.ConcurrentGraphIndexView.)
     */
    interface ScoringView extends View {
        /**
         * Binds prepared numerical state to this view without projecting again.
         * Keep the state unchanged through all uses of the provider, including
         * resumed searches. Providers without this capability reject the call.
         */
        default io.github.jbellis.jvector.graph.similarity.SearchScoreProvider scoreProviderFor(
                io.github.jbellis.jvector.graph.similarity.PreparedQuery query, boolean rerank) {
            throw new UnsupportedOperationException("Prepared query scoring is unavailable");
        }

        /**
         * Exact scores of {@code queryVector} by {@code vsf}, which must be the index's similarity when it records
         * one; an index that does not (one written before version 7 and opened without it) is scored by {@code vsf}.
         */
        ScoreFunction.ExactScoreFunction rerankerFor(VectorFloat<?> queryVector, VectorSimilarityFunction vsf);

        /** Approximate scores of {@code queryVector} by {@code vsf}, under the same rule as {@link #rerankerFor}. */
        ScoreFunction.ApproximateScoreFunction approximateScoreFunctionFor(VectorFloat<?> queryVector, VectorSimilarityFunction vsf);

        /**
         * Whether {@link #approximateScoreFunctionFor} is supported, e.g. because the graph stores fused PQ
         * codes. When it isn't, that method throws {@link UnsupportedOperationException}.
         */
        default boolean hasApproximateScores() {
            return false;
        }

        /** The index's similarity, or null when it is unknown; see {@link GraphIndex#similarityFunction}. */
        default VectorSimilarityFunction similarityFunction() {
            return null;
        }

        /**
         * Exact scores of {@code queryVector} by the index's similarity.
         *
         * @throws IllegalStateException when the index's similarity is unknown
         */
        default ScoreFunction.ExactScoreFunction rerankerFor(VectorFloat<?> queryVector) {
            return rerankerFor(queryVector, knownSimilarity(similarityFunction()));
        }

        /**
         * Approximate scores of {@code queryVector} by the index's similarity.
         *
         * @throws IllegalStateException when the index's similarity is unknown
         */
        default ScoreFunction.ApproximateScoreFunction approximateScoreFunctionFor(VectorFloat<?> queryVector) {
            return approximateScoreFunctionFor(queryVector, knownSimilarity(similarityFunction()));
        }
    }

    /** {@code similarity}, the index's similarity; throws IllegalStateException when it is unknown. */
    private static VectorSimilarityFunction knownSimilarity(VectorSimilarityFunction similarity) {
        if (similarity == null) {
            throw new IllegalStateException("The index's similarity is unknown: an index written before version 7"
                    + " takes it when it is opened");
        }
        return similarity;
    }

    static String prettyPrint(GraphIndex graph) {
        StringBuilder sb = new StringBuilder();
        sb.append(graph);
        sb.append("\n");

        try (var view = graph.getView()) {
            for (int level = 0; level <= graph.getMaxLevel(); level++) {
                sb.append(String.format("# Level %d\n", level));
                NodesIterator it = graph.getNodes(level);
                while (it.hasNext()) {
                    int node = it.nextInt();
                    sb.append("  ").append(node).append(" -> ");
                    for (var neighbors = view.getNeighborsIterator(level, node); neighbors.hasNext(); ) {
                        sb.append(" ").append(neighbors.nextInt());
                    }
                    sb.append("\n");
                }
                sb.append("\n");
            }
        } catch (Exception e) {
            throw new RuntimeException(e);
        }

        return sb.toString();
    }

    // Comparable b/c it gets used in ConcurrentSkipListMap
    final class NodeAtLevel implements Comparable<NodeAtLevel> {
        public final int level;
        public final int node;

        public NodeAtLevel(int level, int node) {
            assert level >= 0 : level;
            assert node >= 0 : node;
            this.level = level;
            this.node = node;
        }

        @Override
        public int compareTo(NodeAtLevel o) {
            int cmp = Integer.compare(level, o.level);
            if (cmp == 0) {
                cmp = Integer.compare(node, o.node);
            }
            return cmp;
        }

        @Override
        public boolean equals(Object o) {
            if (this == o) return true;
            if (!(o instanceof NodeAtLevel)) return false;
            NodeAtLevel that = (NodeAtLevel) o;
            return level == that.level && node == that.node;
        }

        @Override
        public int hashCode() {
            return Objects.hash(level, node);
        }

        @Override
        public String toString() {
            return "NodeAtLevel(level=" + level + ", node=" + node + ")";
        }
    }
}
