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

package io.github.jbellis.jvector.example.benchmarks;

import io.github.jbellis.jvector.example.Grid.ConfiguredSystem;
import io.github.jbellis.jvector.graph.SearchResult;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.types.VectorFloat;

public class QueryExecutor {
    /**
     * Freshly prepared repeats of a mismatched check. Validation runs before warmup, while the JIT is still
     * compiling the distance kernels, and Panama reductions round differently in each compilation tier (the
     * native provider uses Panama kernels too). A kernel compiled between the two searches of a check can
     * change a score by an ulp, which reorders a tie and changes the visited count or a result. A check whose
     * repeat matches is such a transient; a check whose repeats all mismatch is a failure.
     */
    static final int MISMATCH_REPEATS = 2;

    /**
     * Throws when more checks needed a repeat than compilation can explain. A tier change affects the few
     * queries running while it happens, while state carried between searches affects most queries, including
     * ones whose repeats then match.
     */
    public static void checkTransientMismatches(int transients, int count) {
        if (transients > Math.max(10, count / 100))
            throw new IllegalStateException("Concurrent prepared query mismatch in " + transients + " of " + count
                                            + " queries, each matching when repeated");
    }

    /**
     * Outside measurement, checks repeated searches on each caller's owned
     * searcher using one prepared provider. Concurrent callers may form native
     * projection batches; their floating-point reduction can differ slightly
     * from a separate singleton preparation. Kernel-oracle and recall checks
     * validate that numerical work independently. A mismatch is repeated with
     * a freshly prepared provider (see {@link #MISMATCH_REPEATS}).
     *
     * @return true if the first check matched, false if only a repeat did; the
     *         caller passes the count of false results to {@link #checkTransientMismatches}
     */
    public static boolean verifyConcurrentQuery(ConfiguredSystem cs, int topK, int rerankK,
            boolean usePruning, int ordinal) {
        for (int attempt = 0; attempt <= MISMATCH_REPEATS; attempt++) {
            if (searchesMatch(cs, cs.queries(), topK, rerankK, usePruning, ordinal))
                return attempt == 0;
        }
        throw new IllegalStateException("Concurrent prepared query mismatch at " + ordinal);
    }

    private static <Q> boolean searchesMatch(ConfiguredSystem cs, QuerySet<Q> queries, int topK, int rerankK,
            boolean usePruning, int ordinal) {
        var searcher = cs.getSearcher();
        searcher.usePruning(usePruning);
        var provider = queries.scoreProviderFor(queries.get(ordinal), searcher.getView());
        var expected = searcher.search(provider, topK, rerankK,
                                       Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
        var actual = searcher.search(provider, topK, rerankK,
                                     Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
        return sameResult(expected, actual);
    }

    /** Whether two searches returned the same nodes and scores after visiting the same number of nodes. */
    static boolean sameResult(SearchResult expected, SearchResult actual) {
        return java.util.Arrays.equals(expected.getNodes(), actual.getNodes())
                && expected.getVisitedCount() == actual.getVisitedCount();
    }

    /** Executes only traversal/reranking after a caller has prepared the query. */
    public static SearchResult executePreparedQuery(ConfiguredSystem cs, int topK, int rerankK,
            boolean usePruning, io.github.jbellis.jvector.graph.similarity.PreparedQuery prepared) {
        var searcher = cs.getSearcher();
        searcher.usePruning(usePruning);
        return searcher.search(cs.scoreProviderFor(prepared, searcher.getView()), topK, rerankK,
                               Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
    }

    /**
     * Executes the query at index i using the given parameters.
     *
     * @param cs         Configured system that contains the query vectors.
     * @param topK       Number of top results.
     * @param rerankK    Number of candidates for reranking.
     * @param usePruning Whether to use pruning.
     * @param i          The query vector index.
     * @return the SearchResult for query i.
     */
    public static SearchResult executeQuery(ConfiguredSystem cs, int topK, int rerankK, boolean usePruning, int i) {
        return executeQueryAt(cs, cs.queries(), topK, rerankK, usePruning, i);
    }

    private static <Q> SearchResult executeQueryAt(ConfiguredSystem cs, QuerySet<Q> queries, int topK, int rerankK,
                                                   boolean usePruning, int i) {
        return executeQuery(cs, queries, topK, rerankK, usePruning, queries.get(i));
    }

    // Overload to allow single query injection (e.g., for warm-up with random vectors)
    public static SearchResult executeQuery(ConfiguredSystem cs, int topK, int rerankK, boolean usePruning, VectorFloat<?> queryVector
    ) {
        var searcher = cs.getSearcher();
        searcher.usePruning(usePruning);
        var sf = cs.scoreProviderFor(queryVector, searcher.getView());
        return searcher.search(sf, topK, rerankK, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
    }

    /** Executes {@code query}, of the system's vector type, scored by {@code queries}. */
    public static <Q> SearchResult executeQuery(ConfiguredSystem cs, QuerySet<Q> queries, int topK, int rerankK,
                                                boolean usePruning, Q query) {
        var searcher = cs.getSearcher();
        searcher.usePruning(usePruning);
        var sf = queries.scoreProviderFor(query, searcher.getView());
        return searcher.search(sf, topK, rerankK, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
    }
}

