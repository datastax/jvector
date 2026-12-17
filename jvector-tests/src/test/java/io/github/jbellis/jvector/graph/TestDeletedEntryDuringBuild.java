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
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * Deleting a hierarchical graph's entry node while inserts continue must not cut later inserts off from the graph:
 * the entry stays in the graph, with its edges, until cleanup removes it, and inserts navigate through it. The case
 * that matters is an entry alone on its top layer, where no live node is reachable from it on that layer.
 */
public class TestDeletedEntryDuringBuild {
    private static final int DIM = 32, SIZE = 3000, MIN_BEFORE_DELETE = 100, QUERIES = 30, TOP_K = 10;

    @Test
    public void insertsAfterTheEntryIsDeletedStayConnected() throws Exception {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(4242);
        List<VectorFloat<?>> data = new ArrayList<>();
        for (int i = 0; i < SIZE + QUERIES; i++) {
            var v = vts.createFloatVector(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, (float) random.nextGaussian());
            VectorUtil.l2normalize(v);
            data.add(v);
        }
        var vectors = new ListRandomAccessVectorValues(data.subList(0, SIZE), DIM);
        var queries = data.subList(SIZE, SIZE + QUERIES);

        for (var vsf : VectorSimilarityFunction.values()) {
            double withDeletedEntry = recall(vectors, queries, vsf, true);
            double baseline = recall(vectors, queries, vsf, false);
            assertTrue(vsf + ": recall " + withDeletedEntry + " after the entry was deleted mid-build, " + baseline
                    + " with no deletion", withDeletedEntry >= baseline - 0.05);
        }
    }

    /**
     * Recall@10 of a hierarchical graph built single-threaded (so node levels are deterministic). With
     * {@code deleteEntry}, the entry is deleted at the first point, after {@link #MIN_BEFORE_DELETE} inserts, where it
     * is alone on its top layer; every later insert must still get layer-0 neighbors. The deleted node is left out of
     * the truth.
     */
    private static double recall(RandomAccessVectorValues vectors, List<VectorFloat<?>> queries,
                                 VectorSimilarityFunction vsf, boolean deleteEntry) throws Exception {
        var scores = BuildScoreProvider.randomAccessScoreProvider(vectors, vsf);
        try (var builder = new GraphIndexBuilder(scores, DIM, 16, 64, 1.2f, 1.2f, true, false)) {
            var graph = (OnHeapGraphIndex) builder.getGraph();
            int deleted = -1, next = 0;
            for (; next < vectors.size() && deleted < 0; next++) {
                builder.addGraphNode(next, vectors.getVector(next));
                var entry = graph.entryNode();
                if (deleteEntry && next >= MIN_BEFORE_DELETE && entry.level > 0 && graph.size(entry.level) == 1) {
                    builder.markNodeDeleted(entry.node);
                    deleted = entry.node;
                }
            }
            if (deleteEntry) assertTrue(vsf + ": the entry was never alone on its top layer", deleted >= 0);

            int firstAfterDelete = next;
            for (; next < vectors.size(); next++) builder.addGraphNode(next, vectors.getVector(next));
            if (deleteEntry) {
                long isolated = IntStream.range(firstAfterDelete, vectors.size())
                        .filter(n -> graph.getNeighborsIterator(0, n).size() == 0).count();
                assertEquals(vsf + ": nodes inserted after the entry " + deleted + " was deleted with no neighbors",
                        0, isolated);
            }
            builder.cleanup();

            int excluded = deleted;
            int hits = 0;
            for (var q : queries) {
                Set<Integer> truth = IntStream.range(0, vectors.size()).filter(n -> n != excluded).boxed()
                        .sorted(Comparator.comparingDouble((Integer n) -> -vsf.compare(q, vectors.getVector(n))))
                        .limit(TOP_K).collect(Collectors.toSet());
                for (var ns : GraphSearcher.search(q, TOP_K, vectors, vsf, builder.getGraph(), Bits.ALL).getNodes()) {
                    if (truth.contains(ns.node)) hits++;
                }
            }
            return (double) hits / (TOP_K * queries.size());
        }
    }
}
