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

package io.github.jbellis.jvector.example;

import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.NodeArray;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.BQVectors;
import io.github.jbellis.jvector.quantization.CompressedVectors;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.VectorCompressor;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;

/**
 * Measures the heap one build or search thread keeps for scratch, by exercising the real objects.
 *
 * <p>Two parts are measured separately. A {@link GraphSearcher}'s queues and visited sets depend on the graph's
 * shape and the search width, not on the vectors, so they are measured on a small low-dimensional graph with the
 * config's degrees and widths: the retained heap of many searchers, each after several searches. The scoring
 * state a thread holds for one query or insertion (PQ and ASH tables, query copies) depends on the model and the
 * dimension, so it is measured with the real model at full dimension, as the heap threads retain after one
 * preparation each.</p>
 *
 * <p>Searchers measured on {@value #GRAPH_SIZE} nodes visit somewhat fewer nodes than on much larger graphs,
 * so the searcher part is a slight underestimate for them.</p>
 */
final class ScratchProbe {
    static final int GRAPH_SIZE = 20_000;
    private static final int GRAPH_DIMENSION = 16;
    private static final int SEARCHERS = 64;
    private static final int SEARCHES_PER_SEARCHER = 8;
    private static final int SCORING_THREADS = 16;

    private final RandomAccessVectorValues graphVectors;
    private final Map<List<Object>, ImmutableGraphIndex> graphs = new HashMap<>();
    private final Map<List<Object>, Long> searcherBytes = new HashMap<>();
    private final Map<List<Object>, Long> scoringBytes = new HashMap<>();

    ScratchProbe() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(11);
        var list = new ArrayList<VectorFloat<?>>(GRAPH_SIZE);
        for (int i = 0; i < GRAPH_SIZE; i++) {
            var v = vts.createFloatVector(GRAPH_DIMENSION);
            for (int d = 0; d < GRAPH_DIMENSION; d++) v.set(d, (float) random.nextGaussian());
            list.add(v);
        }
        graphVectors = new ListRandomAccessVectorValues(list, GRAPH_DIMENSION);
    }

    /**
     * Scratch one construction thread holds: its insertion searcher, two neighbor arrays, and the scoring state
     * of one insertion with the build codes, or with the source vectors for a full-precision build.
     */
    long buildBytesPerThread(BuildConfig build, CompressedVectors buildCodes, RandomAccessVectorValues sample,
                             VectorSimilarityFunction similarity) {
        int maxDegree = build.layerDegrees().stream().mapToInt(Integer::intValue).max().orElseThrow();
        // insertion searches keep efConstruction candidates
        long searcher = searcherBytes(build, build.efConstruction, build.efConstruction);
        long arrays = 2 * NodeArray.ramBytesUsed(Math.max(build.efConstruction, maxDegree + 1));
        var key = List.<Object>of("build", buildCodes == null ? "none" : buildCodes.getCompressor().toString(),
                sample.dimension(), similarity);
        long scoring = scoringBytes.computeIfAbsent(key, __ -> {
            var provider = buildCodes == null ? BuildScoreProvider.randomAccessScoreProvider(sample, similarity)
                    : buildProvider(buildCodes, similarity);
            return retainedPerThread(() -> provider.searchProviderFor(1));
        });
        return searcher + arrays + scoring;
    }

    /**
     * Scratch one search thread holds for the widest query of the sweep: its searcher and the scoring state of
     * one prepared query (the query vector for full-precision search).
     */
    long searchBytesPerThread(BuildConfig build, SearchConfig search, VectorCompressor<?> searchModel,
                              CompressedVectors searchCodes, RandomAccessVectorValues sample,
                              VectorSimilarityFunction similarity) {
        int topK = 0, rerankK = 0;
        for (var entry : search.topKGrid.entrySet()) {
            for (double overquery : entry.getValue()) {
                topK = Math.max(topK, entry.getKey());
                rerankK = Math.max(rerankK, (int) (entry.getKey() * overquery));
            }
        }
        long searcher = searcherBytes(build, topK, Math.max(topK, rerankK));
        var query = sample.getVector(0);
        long queryBytes = query.ramBytesUsed();
        if (searchCodes == null) return searcher + queryBytes;
        var key = List.<Object>of("search", searchModel.toString(), sample.dimension(), similarity);
        long scoring = scoringBytes.computeIfAbsent(key,
                __ -> retainedPerThread(() -> searchCodes.precomputedScoreFunctionFor(query, similarity)));
        return searcher + queryBytes + scoring;
    }

    private static BuildScoreProvider buildProvider(CompressedVectors codes, VectorSimilarityFunction similarity) {
        if (codes instanceof ASHVectors) return BuildScoreProvider.ashBuildScoreProvider((ASHVectors) codes);
        if (codes instanceof PQVectors) return BuildScoreProvider.pqBuildScoreProvider(similarity, (PQVectors) codes);
        if (codes instanceof BQVectors) return BuildScoreProvider.bqBuildScoreProvider((BQVectors) codes);
        throw new IllegalArgumentException("No build scoring for " + codes.getClass().getSimpleName());
    }

    /** Retained heap of one searcher after searches of this width, averaged over many live searchers. */
    private long searcherBytes(BuildConfig build, int topK, int rerankK) {
        var graph = graph(build);
        var key = List.<Object>of(build.layerDegrees(), build.neighborOverflow, build.addHierarchy,
                build.efConstruction, topK, rerankK);
        return searcherBytes.computeIfAbsent(key, __ -> {
            var queries = new Random(5);
            // a first searcher loads its classes, so they are not counted against the measured ones
            search(new GraphSearcher(graph), graph, queries, topK, rerankK);
            var searchers = new ArrayList<GraphSearcher>(SEARCHERS);
            long before = retainedHeap();
            for (int s = 0; s < SEARCHERS; s++) {
                searchers.add(search(new GraphSearcher(graph), graph, queries, topK, rerankK));
            }
            long bytes = (retainedHeap() - before) / SEARCHERS;
            for (var searcher : searchers) {
                try {
                    searcher.close();
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            }
            return Math.max(0, bytes);
        });
    }

    private GraphSearcher search(GraphSearcher searcher, ImmutableGraphIndex graph, Random queries, int topK, int rerankK) {
        for (int q = 0; q < SEARCHES_PER_SEARCHER; q++) {
            var query = graphVectors.getVector(queries.nextInt(GRAPH_SIZE));
            var ssp = DefaultSearchScoreProvider.exact(query, VectorSimilarityFunction.EUCLIDEAN, graphVectors);
            searcher.search(ssp, topK, rerankK, 0.0f, Float.NEGATIVE_INFINITY, Bits.ALL);
        }
        return searcher;
    }

    private ImmutableGraphIndex graph(BuildConfig build) {
        var key = List.<Object>of(build.layerDegrees(), build.neighborOverflow, build.addHierarchy, build.efConstruction);
        return graphs.computeIfAbsent(key, __ -> {
            var scores = BuildScoreProvider.randomAccessScoreProvider(graphVectors, VectorSimilarityFunction.EUCLIDEAN);
            var builder = new GraphIndexBuilder(scores, GRAPH_DIMENSION, build.layerDegrees(), build.efConstruction,
                    build.neighborOverflow, 1.2f, build.addHierarchy, false);
            return builder.build(graphVectors);
        });
    }

    /**
     * Heap one thread retains after one call: what it holds in thread-locals plus the call's result, averaged
     * over threads kept alive together. Scorers keep their tables in thread-locals and reuse them, so this is what
     * each working thread holds. Retained heap, not allocation, is measured: before the JIT compiles the scorer,
     * interpreted Vector API code allocates megabytes of short-lived boxes per call, which a thread never holds.
     * The call runs on this thread first, so class loading is not counted.
     */
    private static long retainedPerThread(Supplier<?> call) {
        if (call.get() == null) throw new IllegalStateException();
        var started = new CountDownLatch(SCORING_THREADS);
        var release = new CountDownLatch(1);
        var threads = new ArrayList<Thread>(SCORING_THREADS);
        long before = retainedHeap();
        try {
            for (int i = 0; i < SCORING_THREADS; i++) {
                var thread = new Thread(() -> {
                    var result = call.get();
                    started.countDown();
                    try {
                        release.await();
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                    // keeps the result reachable until measured
                    if (result == null) throw new IllegalStateException();
                });
                thread.setDaemon(true);
                thread.start();
                threads.add(thread);
            }
            started.await();
            return Math.max(0, (retainedHeap() - before) / SCORING_THREADS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException(e);
        } finally {
            release.countDown();
            for (var thread : threads) {
                try {
                    thread.join();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
        }
    }

    /** Heap still reachable after repeated full collections. */
    static long retainedHeap() {
        var memory = ManagementFactory.getMemoryMXBean();
        long previous = Long.MAX_VALUE;
        for (int i = 0; i < 10; i++) {
            System.gc();
            try {
                Thread.sleep(50);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            }
            long used = memory.getHeapMemoryUsage().getUsed();
            if (used >= previous) return used;
            previous = used;
        }
        return previous;
    }
}
