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

import io.github.jbellis.jvector.disk.BufferedRandomAccessWriter;
import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.example.benchmarks.AccuracyBenchmark;
import io.github.jbellis.jvector.example.yaml.Measurement;
import io.github.jbellis.jvector.example.benchmarks.CountBenchmark;
import io.github.jbellis.jvector.example.benchmarks.LatencyBenchmark;
import io.github.jbellis.jvector.example.benchmarks.QueryBenchmark;
import io.github.jbellis.jvector.example.benchmarks.QueryTester;
import io.github.jbellis.jvector.example.benchmarks.ThroughputBenchmark;
import io.github.jbellis.jvector.example.benchmarks.diagnostics.BenchmarkDiagnostics;
import io.github.jbellis.jvector.example.benchmarks.diagnostics.DiagnosticLevel;
import io.github.jbellis.jvector.example.benchmarks.FloatQuerySet;
import io.github.jbellis.jvector.example.benchmarks.Int8QuerySet;
import io.github.jbellis.jvector.example.benchmarks.QuerySet;
import io.github.jbellis.jvector.example.benchmarks.datasets.BaseDataSet;
import io.github.jbellis.jvector.example.benchmarks.datasets.ByteDataSet;
import io.github.jbellis.jvector.example.benchmarks.datasets.DataSet;
import io.github.jbellis.jvector.example.reporting.RunArtifacts;
import io.github.jbellis.jvector.example.util.CompressorParameters;
import io.github.jbellis.jvector.example.util.OnDiskGraphIndexCache;
import io.github.jbellis.jvector.management.GraphIndexBuilderConfig;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.diversity.VamanaDiversityProvider;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.*;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.quantization.CompressedVectors;
import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.MutableASHVectors;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineAffineInt8Vectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.quantization.NVQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.quantization.VectorCompressor;
import io.github.jbellis.jvector.util.ExplicitThreadLocal;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.*;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * Tests a grid of configurations against a dataset
 */
public class Grid {

    private static final String compressorCacheDir = "compressor_cache";

    private static final String indexCacheDir = "index_cache";

    private static final String dirPrefix = "BenchGraphDir";

    private enum Phase { INDEX, SEARCH }

    private static final Map<String,Double> indexBuildTimes = new HashMap<>();

    private static int diagnostic_level;

    /**
     * Get the index build time for a dataset
     *
     * @deprecated Returns the most recent build for the dataset, which is not the current build config's
     * when its indexes came from the index cache. Grid no longer reads it.
     */
    @Deprecated
    public static Double getIndexBuildTimeSeconds(String datasetName) {
        return indexBuildTimes.get(datasetName);
    }

    /**
     * Runs {@code spec} against {@code ds}, printing console tables and writing experiments.csv rows as
     * selected by {@code artifacts}.
     */
    public static void run(BaseDataSet ds, GridSpec spec, RunArtifacts artifacts) throws IOException {
        runGrid(ds, spec, () -> setupBenchmarks(artifacts.benchmarksToCompute()), reportingListeners(artifacts), artifacts);
    }

    /**
     * Runs {@code spec} against {@code ds} with the fixed regression benchmarks, printing console tables
     * and returning one result per measurement.
     */
    public static List<BenchResult> runAndCollectResults(BaseDataSet ds, GridSpec spec) throws IOException {
        var collector = new BenchResultCollector();
        runGrid(ds, spec, Grid::regressionBenchmarks,
                List.of(new ConsoleReportListener(RunArtifacts.disabled()), collector), RunArtifacts.disabled());
        return collector.results();
    }

    /** Console tables and experiments.csv rows, as selected by run-config.yml. */
    private static List<GridListener> reportingListeners(RunArtifacts artifacts) {
        return List.of(new ConsoleReportListener(artifacts), new ExperimentsLogListener(artifacts));
    }

    /**
     * Shared sweep used by every entry point.
     *
     * @param benchmarks creates the query benchmarks for each index and search compressor
     * @param listeners receive every measurement, in order
     */
    private static void runGrid(BaseDataSet ds,
                                GridSpec spec,
                                Supplier<List<QueryBenchmark>> benchmarks,
                                List<GridListener> listeners, RunArtifacts artifacts) throws IOException
    {
        // Resolve every point first, so an incomplete sweep fails before any build.
        final List<BuildConfig> buildPoints = spec.buildPoints();
        var searchCases = spec.search.cases();
        if (ds instanceof ByteDataSet) validateInt8Cases((ByteDataSet) ds, buildPoints, searchCases);
        else validateCases((DataSet) ds, buildPoints, searchCases, spec);
        boolean success = false;

        // Always use a fresh temp directory for per-run artifacts
        final Path workDir = Files.createTempDirectory(dirPrefix);

        // Initialize index cache (creates stable directory when enabled, cleans up stale temp files; no-op otherwise)
        final OnDiskGraphIndexCache cache =
                spec.enableIndexCache
                        ? OnDiskGraphIndexCache.initialize(Paths.get(indexCacheDir))
                        : OnDiskGraphIndexCache.disabled();

        try {
            for (var build : buildPoints) {
                for (var search : searchCases) {
                    if (ds instanceof ByteDataSet) {
                        runOneInt8Graph(INT8_FEATURES, build, search, (ByteDataSet) ds, workDir, benchmarks, listeners);
                        continue;
                    }
                    var features = spec.featuresFor(build, search);
                    if (build.indexType == null) {
                        runOneGraph(cache, features, build, search, (DataSet) ds, workDir, benchmarks, listeners, artifacts);
                    } else {
                        for (var featureSet : features) {
                            runOneGraph(cache, List.of(featureSet), build, search, (DataSet) ds, workDir, benchmarks, listeners, artifacts);
                        }
                    }
                }
            }
            success = true; // Helps with Exception attribution
        } finally {
            try {
                // Final attempt to wipe workDir and its children
                wipeDirectory(workDir);
            } catch (IOException e) {
                if (success) {
                    // The run was fine, but cleanup failed
                    throw new IOException("Run succeeded, but cleanup failed: " + workDir, e);
                } else {
                    // If crashing, don't mask another Exception.
                    System.err.println("Warning: Cleanup failed during crash: " + e.getMessage());
                }
            }

            if (spec.enableIndexCache) {
                System.out.println("Preserving index cache directory: " + indexCacheDir);
            }
            cachedCompressors.clear();
        }
    }

    private static void validateCases(DataSet ds, List<BuildConfig> builds, List<SearchConfig> searches, GridSpec spec) {
        boolean usesAshProjection = false;
        for (var build : builds) {
            if (build.indexType == null) continue;
            var construction = build.buildCompressor.apply(ds);
            var ashMode = construction instanceof CompressorParameters.ASHParameters
                    ? GraphBuilderFactory.ashConstructionMode(build) : null;
            construction.validateFor(ds, false, ashMode);
            usesAshProjection |= ashMode != null && !"symmetric-all".equals(ashMode);
            for (var search : searches) {
                var traversal = search.searchCompressors.get(0).apply(ds);
                boolean fused = spec.featuresFor(build, search).stream().anyMatch(Grid::hasFusedScoring);
                traversal.validateFor(ds, fused, null);
                usesAshProjection |= traversal instanceof CompressorParameters.ASHParameters;
                if ("queued".equals(search.queryExecution)
                        && (long) search.resolvedRequestsPerWorker() * queryWorkerCountForMachine() > Integer.MAX_VALUE) {
                    throw new IllegalArgumentException("search.requestsPerWorker exceeds the queue limit at the selected worker count");
                }
            }
        }
        String projection = System.getProperty("jvector.ash.queryProjection", "auto");
        if (usesAshProjection && ("fp16".equals(projection) || "int8".equals(projection))) {
            // Use the same provider and source dimension as the configured projection.
            VectorizationProvider.getInstance().getVectorUtilSupport()
                    .prepareAshProjection(new float[1][ds.getDimension()]).forQueryScoring();
        }
    }

    /** An int8 index stores its int8 vectors inline and scores them exactly. */
    private static final List<Set<FeatureId>> INT8_FEATURES = List.of(EnumSet.of(FeatureId.INLINE_BYTE_VECTORS));

    /** Int8 indexes are built on disk without compression, reranking, fused codes, streaming or the index cache. */
    private static void validateInt8Cases(ByteDataSet ds, List<BuildConfig> builds, List<SearchConfig> searches) {
        for (var build : builds) {
            if (!"onDisk".equals(build.indexType) || build.streaming
                    || (build.rerankingType != null && !"None".equals(build.rerankingType))) {
                throw new IllegalArgumentException(ds.getName() + " is an int8 dataset: use construction.type onDisk, "
                        + "reranking.type None and no streaming");
            }
        }
        for (var search : searches) {
            if ("queued".equals(search.queryExecution)
                    && (long) search.resolvedRequestsPerWorker() * queryWorkerCountForMachine() > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("search.requestsPerWorker exceeds the queue limit at the selected worker count");
            }
        }
    }

    /** What besides the graph settings determines a saved in-memory index: its compression and how it was built. */
    private static String inMemoryIdentity(BuildConfig build, CompressorParameters buildParams, DataSet ds) {
        String ashMode = buildParams instanceof CompressorParameters.ASHParameters
                ? GraphBuilderFactory.ashConstructionMode(build) : null;
        return compressorId(buildParams, ds) + (ashMode == null ? "" : ":" + ashMode) + streamingIdentity(build);
    }

    /** A streaming build's graph and codes depend on how it started and on its insert threads; empty otherwise. */
    private static String streamingIdentity(BuildConfig build) {
        return (build.streaming ? ":streaming:cold" + Objects.requireNonNullElse(build.coldStartSize, 0)
                + ":inserts" + GraphBuilderFactory.constructionThreads(build) : "")
                + (Boolean.getBoolean(VamanaDiversityProvider.SINGLE_PASS_PROPERTY) ? ":singlePass" : "");
    }

    private static boolean hasFusedScoring(Set<FeatureId> features) {
        return FeatureProviders.anyMatch(features, FeatureProvider::providesApproximateScoring);
    }

    private static int queryWorkerCountForMachine() {
        return Math.max(1, Math.min(Runtime.getRuntime().availableProcessors(), PhysicalCoreExecutor.getPhysicalCoreCount()));
    }

    /**
     * Iterates through the path and deletes everything inside, then the path itself.
     */
    private static void wipeDirectory(Path path) throws IOException {
        if (path == null || !Files.exists(path)) return;

        final IOException[] lastError = { null };

        try (var stream = Files.walk(path)) {
            stream.sorted(Comparator.reverseOrder())
                    .forEach(p -> {
                        try {
                            Files.deleteIfExists(p);
                        } catch (IOException e) {
                            lastError[0] = e; // Capture the last reason for failure
                        }
                    });
        }
        // Final Check: If the directory still exists, the wipe failed.
        if (Files.exists(path)) {
            throw new IOException("Failed to completely delete index directory: " + path, lastError[0]);
        }
    }

    static void runOneGraph(OnDiskGraphIndexCache cache,
                            List<? extends Set<FeatureId>> featureSets,
                            int M,
                            int efConstruction,
                            float neighborOverflow,
                            boolean addHierarchy,
                            boolean refineFinalGraph,
                            Function<DataSet, CompressorParameters> buildCompressor,
                            List<Function<DataSet, CompressorParameters>> compressionGrid,
                            Map<Integer, List<Double>> topKGrid,
                            List<Boolean> usePruningGrid,
                            RunArtifacts artifacts,
                            DataSet ds,
                            Path workDirectory) throws IOException
    {
        var build = BuildConfig.builder()
                .M(M)
                .efConstruction(efConstruction)
                .neighborOverflow(neighborOverflow)
                .addHierarchy(addHierarchy)
                .refineFinalGraph(refineFinalGraph)
                .buildCompressor(buildCompressor)
                .build();
        var search = SearchConfig.builder()
                .searchCompressors(compressionGrid)
                .topKGrid(topKGrid)
                .usePruningGrid(usePruningGrid)
                .build();
        runOneGraph(cache, featureSets, build, search, ds, workDirectory,
                () -> setupBenchmarks(artifacts.benchmarksToCompute()), reportingListeners(artifacts), artifacts);
    }

    private static void runOneGraph(OnDiskGraphIndexCache cache,
                                    List<? extends Set<FeatureId>> featureSets,
                                    BuildConfig build,
                                    SearchConfig search,
                                    DataSet ds,
                                    Path workDirectory,
                                    Supplier<List<QueryBenchmark>> benchmarks,
                                    List<GridListener> listeners, RunArtifacts artifacts) throws IOException
    {
        // Prepare to collect index construction metrics for reporting....
        var constructionMetrics = new ConstructionMetrics(build.indexType != null);

        // Capture initial memory and disk state
        try (var diagnostics = new BenchmarkDiagnostics(getDiagnosticLevel())) {
            diagnostics.startMonitoring("testDirectory", workDirectory);
            diagnostics.startMonitoring("indexCache", Paths.get(indexCacheDir));
            diagnostics.capturePrePhaseSnapshot("Graph Build");
            ConsoleSections.stage("Construction");
            System.out.println("Index files: " + workDirectory.toAbsolutePath()
                    + (cache.isEnabled() ? " (saved indexes: " + cache.cacheDir().toAbsolutePath() + ")" : ""));
            System.out.printf("%s: Dataset similarity function is %s%n", ds.getName(), ds.getSimilarityFunction());

            // Resolve build compressor (and label quant type) so we can record compute time
            var buildParams = build.buildCompressor == null ? CompressorParameters.NONE : build.buildCompressor.apply(ds);
            Supplier<VectorCompressor<?>> buildCodec = () -> buildParams == CompressorParameters.NONE
                    ? null : getCompressor(buildParams, ds, constructionMetrics, Phase.INDEX, quantTypeOf(buildParams));

            VectorCompressor<?> buildCompressorObj = null;
            IndexBuildStrategy strategy;
            if ("onDisk".equals(build.indexType)) {
                var searchParams = search.searchCompressors.get(0).apply(ds);
                boolean fused = featureSets.stream().anyMatch(Grid::hasFusedScoring);
                Supplier<VectorCompressor<?>> fusedCodec = fused
                        ? () -> getCompressor(searchParams, ds, constructionMetrics, Phase.INDEX, quantTypeOf(searchParams))
                        : null;
                // The graph depends on query projection only when construction scores with it;
                // symmetric-all scoring never projects, so its graphs are shared across precisions.
                String ashMode = buildParams instanceof CompressorParameters.ASHParameters
                        ? GraphBuilderFactory.ashConstructionMode(build) : null;
                String cacheIdentity = "schema3:" + compressorId(buildParams, ds)
                        + (ashMode == null ? ""
                                : ":" + ashMode + ("symmetric-all".equals(ashMode) ? ""
                                        : ":" + System.getProperty("jvector.ash.queryProjection", "auto")))
                        + (fused ? ":" + compressorId(searchParams, ds) : "")
                        + (build.pageAlignment == null ? "" : ":page" + build.pageAlignment)
                        + streamingIdentity(build);
                strategy = new CompressedOnDiskBuild(cache, workDirectory, buildCodec, constructionMetrics,
                        fusedCodec, cacheIdentity);
            } else if (build.streaming) {
                // The index encodes as vectors arrive; a model is trained up front only for a warm start.
                Supplier<IndexBuildStrategy> fresh = () -> new StreamingBuild(buildParams,
                        () -> GraphBuilderFactory.inConstructionPool(build, buildCodec::get));
                strategy = cache.isEnabled()
                        ? new SavedInMemoryBuild(cache, inMemoryIdentity(build, buildParams, ds), fresh, () -> null, true)
                        : fresh.get();
            } else if ("inMemory".equals(build.indexType) && cache.isEnabled()) {
                // Encoded only on a cache miss; the saved codes are searched when they match the search compression.
                var encodedForBuild = new java.util.concurrent.atomic.AtomicReference<CompressedVectors>();
                strategy = new SavedInMemoryBuild(cache, inMemoryIdentity(build, buildParams, ds), () -> {
                    var encoded = encodeForConstruction(GraphBuilderFactory.inConstructionPool(build, buildCodec::get),
                            ds.getBaseRavv(), constructionMetrics, GraphBuilderFactory.constructionPool(build));
                    encodedForBuild.set(encoded);
                    return new InMemoryBuild(workDirectory, encoded);
                }, encodedForBuild::get, false);
            } else {
                buildCompressorObj = GraphBuilderFactory.inConstructionPool(build, buildCodec::get);
                if ("inMemory".equals(build.indexType)) {
                    strategy = new InMemoryBuild(workDirectory,
                            encodeForConstruction(buildCompressorObj, ds.getBaseRavv(), constructionMetrics,
                                    GraphBuilderFactory.constructionPool(build)));
                } else {
                    strategy = buildCompressorObj == null ? new InMemoryBuild(workDirectory)
                            : new CompressedOnDiskBuild(cache, workDirectory, buildCompressorObj, constructionMetrics);
                }
            }
            var built = strategy.build(featureSets, build, ds);
            if (strategy instanceof CompressedOnDiskBuild) {
                buildCompressorObj = ((CompressedOnDiskBuild) strategy).buildCompressor();
            }
            final String buildCompressorString = buildCompressorObj == null
                    ? compressorId(buildParams, ds) : buildCompressorObj.toString();
            // Null when every index came from the index cache. Read it from here, not the per-dataset map,
            // which still holds the previous build config's time in that case.
            Double indexBuildTimeS = built.buildTimeS;
            if (indexBuildTimeS != null) {
                indexBuildTimes.put(ds.getName(), indexBuildTimeS);
            }
            var indexes = inConfiguredOrder(built.indexes, featureSets);
            // Each index file is evicted once, before its first search, when the run asks for cold searches.
            var evictedFiles = new HashSet<Path>();

            // Capture post-build memory and disk state
            diagnostics.capturePostPhaseSnapshot("Graph Build");
            var buildSnapshot = diagnostics.getLatestSystemSnapshot();

            diagnostics.printDiskStatistics("Graph Index Build");
            if (indexBuildTimeS != null && constructionMetrics.graphBuildTimeS != null) {
                System.out.printf(java.util.Locale.ROOT, "Index build time: %.1f s (graph %.1f s, flush %.1f s)%n%n",
                        indexBuildTimeS, constructionMetrics.graphBuildTimeS, constructionMetrics.flushTimeS);
            } else if (indexBuildTimeS != null) {
                System.out.printf(java.util.Locale.ROOT, "Index build time: %.1f s%n%n", indexBuildTimeS);
            } else {
                System.out.printf("Index build time: not measured, all indexes loaded from the index cache%n%n");
            }
            constructionMetrics.indexBuildTimeS = indexBuildTimeS;

            try {
                for (var cpSupplier : search.searchCompressors) {
                    indexes.forEach((features, index) -> {
                        constructionMetrics.indexFileSizeBytes = built.fileSize(features);
                        constructionMetrics.codesFileSizeBytes = built.codesFileSize(features);
                        var indexFile = built.files.get(features);
                        if (measurement != null && measurement.evictIndex() && indexFile != null && evictedFiles.add(indexFile)) {
                            evictFromPageCache(ds.getName(), indexFile);
                        }
                        final Set<FeatureId> featureSetForIndex = index instanceof OnDiskGraphIndex ? ((OnDiskGraphIndex) index).getFeatureSet() : Set.of();

                        // Per (index, cpSupplier) config, so an index without search compression never reports
                        // the previous index's search timings.
                        constructionMetrics.resetSearch();

                        CompressedVectors cv;
                        if (hasFusedScoring(featureSetForIndex)) {
                            cv = null;
                            System.out.format("%s: using fused traversal codes from the disk index%n", ds.getName());
                        } else {
                            var searchParams = cpSupplier.apply(ds);
                            String searchQuantType = quantTypeOf(searchParams); // "PQ", "BQ", or null
                            // Codes written with the index and loaded when it was opened, as a deployed searcher has them.
                            var loaded = built.storedCodes.get(features);
                            var stored = loaded == null ? null : loaded.codes;
                            // An index that built its own codes is searched with them; codes from a file are used
                            // when they describe the configured search compression.
                            boolean useStored = stored != null
                                    && (loaded.builtWithIndex || searchParams.describes(stored.getCompressor()));
                            var compressor = useStored || build.indexType != null && searchParams == CompressorParameters.NONE
                                    ? null
                                    : getCompressor(searchParams, ds, constructionMetrics, Phase.SEARCH, searchQuantType);

                            if (useStored && loaded.builtWithIndex) {
                                cv = stored;
                                // Written beside a flushed streaming index and loaded with it, or kept in memory.
                                if (loaded.seconds > 0) constructionMetrics.search(searchQuantType).recordLoad(loaded.seconds);
                                System.out.format("%s: using the %d %s codes the index built as vectors arrived%s [%.2f MB]%n",
                                        ds.getName(), stored.count(), stored.getCompressor(),
                                        loaded.seconds > 0 ? ", loaded with the index" : "",
                                        stored.ramBytesUsed() / 1024f / 1024f);
                            } else if (useStored) {
                                cv = stored;
                                constructionMetrics.search(searchQuantType).recordLoad(loaded.seconds);
                                System.out.format("%s: using the %d %s traversal codes stored with the index [%.2f MB]%n", ds.getName(),
                                        stored.count(), stored.getCompressor(), stored.ramBytesUsed() / 1024f / 1024f);
                            } else if (compressor == null) {
                                cv = null;
                                System.out.format("%s: No search compressor configured, FULL PRECISION vectors will be used for search%n", ds.getName());
                            } else {
                                long start = System.nanoTime();
                                cv = constructionMetrics.search(searchQuantType)
                                        .timeEncode(() -> compressor.encodeAll(ds.getBaseRavv()));
                                double encodingTimeS = (System.nanoTime() - start) / 1_000_000_000.0;
                                if (cv == null) {
                                    throw new IllegalStateException(String.format(
                                            "Compressor '%s' was provided but failed to encode vectors for dataset '%s'. " +
                                                    "Aborting to prevent false recall results.", compressor, ds.getName()));
                                }
                                System.out.format("%s: %s encoded %d vectors [%.2f MB] in %.2fs%n", ds.getName(), compressor, ds.getBaseVectors().size(), (cv.ramBytesUsed() / 1024f / 1024f), encodingTimeS);
                            }
                        }

                        NVQVectors memoryReranker = null;
                        if (build.inMemoryIndex() && "NVQ".equals(build.rerankingType)) {
                            var base = ds.getBaseRavv();
                            var nvq = constructionMetrics.index("NVQ").timeCompute(() -> NVQProvider.train(base, null));
                            memoryReranker = (NVQVectors) constructionMetrics.index("NVQ").timeEncode(() -> nvq.encodeAll(base));
                        }
                        // Each search worker count queries this same index with its own query workers.
                        for (Integer workers : search.workerCounts()) {
                            ConsoleSections.stage(workers == null ? "Search"
                                    : "Search: " + workers + (workers == 1 ? " worker" : " workers"));
                            try (var cs = new ConfiguredSystem(ds, index, cv, featureSetForIndex, build.rerankingType,
                                    memoryReranker)) {
                                if (search.compression != null) {
                                    cs.configureQueryExecution(search.queryExecution, search.queuedBatchSize(),
                                            workers, search.resolvedRequestsPerWorker());
                                }
                                var traversal = cv == null ? null : cv.getCompressor();
                                if (traversal == null && build.indexType != null) traversal = cs.fusedCompressor();
                                var ctx = new SearchContext(ds, build, search, features, featureSetForIndex,
                                        buildCompressorString, cpSupplier,
                                        traversal == null ? "None" : traversal.toString(),
                                        indexBuildTimeS, built.fileSize(features), buildSnapshot,
                                        queryParameters(cs), cs.ashQueryProjectionModel());
                                testConfiguration(cs, ctx, constructionMetrics, workDirectory, benchmarks, listeners);
                            } catch (Exception e) {
                                throw new RuntimeException(e);
                            }
                        }
                    });
                }

                // Log final diagnostics summary
                if (diagnostic_level > 0) {
                    diagnostics.logSummary();
                }
            } finally {
                // Close before deleting: a failed search must not leave files open or mapped.
                for (var index : indexes.values()) {
                    try {
                        index.close();
                    } catch (Exception e) {
                        // Log and move on; don't let a close-fail mask a real exception
                        System.err.println("Cleanup Failed: Could not close index -> " + e.getMessage());
                    }
                }
                // Clean up the tmp files for this run
                for (int n = 0; n < featureSets.size(); n++) {
                    Path p = workDirectory.resolve("graph" + n);
                    try {
                        Files.deleteIfExists(p);
                    } catch (IOException e) {
                        // Log and move on; don't let a delete-fail mask a real exception
                        System.err.println("Cleanup Failed: Could not delete " + p.getFileName() + " -> " + e.getMessage());
                    }
                }
            }
        }
    }

    /**
     * Builds one int8 index per feature set and runs the benchmarks against it, as {@link #runOneGraph} does for
     * float datasets. Int8 indexes have no compression, so each one is searched once per search worker count.
     */
    private static void runOneInt8Graph(List<? extends Set<FeatureId>> featureSets,
                                        BuildConfig build,
                                        SearchConfig search,
                                        ByteDataSet ds,
                                        Path workDirectory,
                                        Supplier<List<QueryBenchmark>> benchmarks,
                                        List<GridListener> listeners) throws IOException
    {
        var constructionMetrics = new ConstructionMetrics(true);
        try (var diagnostics = new BenchmarkDiagnostics(getDiagnosticLevel())) {
            diagnostics.startMonitoring("testDirectory", workDirectory);
            diagnostics.capturePrePhaseSnapshot("Graph Build");
            ConsoleSections.stage("Construction");
            System.out.println("Index files: " + workDirectory.toAbsolutePath());
            System.out.printf("%s: Dataset similarity function is %s%n", ds.getName(), ds.getSimilarityFunction());

            var built = new Int8Build(workDirectory, constructionMetrics).build(featureSets, build, ds);
            Double indexBuildTimeS = built.buildTimeS;
            indexBuildTimes.put(ds.getName(), indexBuildTimeS);
            var indexes = inConfiguredOrder(built.indexes, featureSets);
            var evictedFiles = new HashSet<Path>();

            diagnostics.capturePostPhaseSnapshot("Graph Build");
            var buildSnapshot = diagnostics.getLatestSystemSnapshot();
            diagnostics.printDiskStatistics("Graph Index Build");
            System.out.printf(java.util.Locale.ROOT, "Index build time: %.1f s (graph %.1f s, flush %.1f s)%n%n",
                    indexBuildTimeS, constructionMetrics.graphBuildTimeS, constructionMetrics.flushTimeS);
            constructionMetrics.indexBuildTimeS = indexBuildTimeS;

            try {
                for (var entry : indexes.entrySet()) {
                    var features = entry.getKey();
                    var index = entry.getValue();
                    constructionMetrics.indexFileSizeBytes = built.fileSize(features);
                    var indexFile = built.files.get(features);
                    if (measurement != null && measurement.evictIndex() && indexFile != null && evictedFiles.add(indexFile)) {
                        evictFromPageCache(ds.getName(), indexFile);
                    }
                    var featureSetForIndex = ((OnDiskGraphIndex) index).getFeatureSet();
                    constructionMetrics.resetSearch();
                    System.out.format("%s: No search compressor configured, int8 vectors will be used for search%n",
                            ds.getName());
                    for (Integer workers : search.workerCounts()) {
                        ConsoleSections.stage(workers == null ? "Search"
                                : "Search: " + workers + (workers == 1 ? " worker" : " workers"));
                        try (var cs = new ConfiguredSystem(ds, index, featureSetForIndex)) {
                            if (search.compression != null) {
                                cs.configureQueryExecution(search.queryExecution, search.queuedBatchSize(),
                                        workers, search.resolvedRequestsPerWorker());
                            }
                            var ctx = new SearchContext(ds, build, search, features, featureSetForIndex, "None",
                                    search.searchCompressors.get(0), "None", indexBuildTimeS,
                                    built.fileSize(features), buildSnapshot, queryParameters(cs), null);
                            testConfiguration(cs, ctx, constructionMetrics, workDirectory, benchmarks, listeners);
                        } catch (Exception e) {
                            throw new RuntimeException(e);
                        }
                    }
                }
                if (diagnostic_level > 0) {
                    diagnostics.logSummary();
                }
            } finally {
                // Close before deleting: a failed search must not leave files open or mapped.
                for (var index : indexes.values()) {
                    try {
                        index.close();
                    } catch (Exception e) {
                        System.err.println("Cleanup Failed: Could not close index -> " + e.getMessage());
                    }
                }
                for (var file : built.files.values()) {
                    try {
                        Files.deleteIfExists(file);
                    } catch (IOException e) {
                        System.err.println("Cleanup Failed: Could not delete " + file.getFileName() + " -> " + e.getMessage());
                    }
                }
            }
        }
    }

    private static Map<String, Object> queryParameters(ConfiguredSystem cs) {
        Map<String, Object> queryParams = new LinkedHashMap<>();
        queryParams.put("executionMode", cs.usesQueuedExecution() ? "queued" : "direct");
        if (cs.usesQueuedExecution()) {
            queryParams.put("workers", cs.queryWorkerCount());
            queryParams.put("queueCapacity", cs.queryQueueCapacity());
            queryParams.put("maxBatchSize", cs.queryBatchSize());
            var preparer = cs.queryPreparer();
            queryParams.put("batchPreparation", preparer != null && preparer.supportsBatchPreparation());
        } else {
            int threads = cs.directCallerThreads();
            queryParams.put("callerThreads", threads == 0 ? "common pool" : threads);
        }

        return queryParams;
    }


    // Entry-point policy only; the library's writer selection remains unchanged.
    static void configureWriterForBenchmark() {
        String value = System.getProperty("jvector.parallel_writer", "true").trim();
        if (!value.equalsIgnoreCase("true") && !value.equalsIgnoreCase("false"))
            throw new IllegalArgumentException("jvector.parallel_writer must be true or false");
        GraphIndexBuilderConfig.getInstance().setParallelBuild(Boolean.parseBoolean(value));
    }

    /** Run YAML measurement settings for this invocation; null keeps the built-in behavior. */
    private static Measurement measurement;

    public static void setMeasurement(Measurement settings) {
        measurement = settings;
    }

    /** Drops an index file from the page cache; pages the open index has already touched stay resident. */
    private static void evictFromPageCache(String dataset, Path indexFile) {
        try {
            var residency = ColdFileCache.evict(indexFile);
            System.out.printf("%s: index evicted from the page cache (%,d of %,d pages still resident)%n",
                    dataset, residency.residentPages, residency.totalPages);
        } catch (IOException e) {
            throw new UncheckedIOException("measurement.evictIndex could not evict " + indexFile, e);
        }
    }

    /** The throughput benchmark with the run's warmup and timed-pass settings. */
    private static ThroughputBenchmark throughputBenchmark() {
        var settings = measurement == null || measurement.throughput == null
                ? new Measurement.Throughput() : measurement.throughput;
        return ThroughputBenchmark.createEmpty(settings.warmupPasses(), settings.passes())
                .withMeasurement(settings.warmup(), settings.untilCompiled(), settings.minSeconds());
    }

    public static void setDiagnosticLevel(int diagLevel) {
        diagnostic_level = diagLevel;
    }

    private static DiagnosticLevel getDiagnosticLevel() {
        switch (diagnostic_level) {
            case 0:
                return DiagnosticLevel.NONE;
            case 1:
                return DiagnosticLevel.BASIC;
            case 2:
                return DiagnosticLevel.DETAILED;
            case 3:
                return DiagnosticLevel.VERBOSE;
            default:
                return DiagnosticLevel.NONE; // fallback for invalid values
        }
    }

    // avoid recomputing the compressor repeatedly (this is a relatively small memory footprint)
    static final Map<String, VectorCompressor<?>> cachedCompressors = new HashMap<>();

    /**
     * The built indexes in the order their feature sets were configured, so output order is the same on
     * every run. EnumSet hash codes come from identity hashes, so HashMap order over them varies by JVM.
     */
    private static Map<Set<FeatureId>, ImmutableGraphIndex> inConfiguredOrder(
            Map<Set<FeatureId>, ImmutableGraphIndex> built, List<? extends Set<FeatureId>> featureSets) {
        Map<Set<FeatureId>, ImmutableGraphIndex> ordered = new LinkedHashMap<>();
        for (var features : featureSets) {
            var index = built.get(features);
            if (index != null) {
                ordered.putIfAbsent(features, index);
            }
        }
        // Keep anything else a strategy returned so it is still searched and closed.
        built.forEach(ordered::putIfAbsent);
        return ordered;
    }

    /** Runs every query configuration against one index and search compressor, reporting each row to the listeners. */
    private static void testConfiguration(ConfiguredSystem cs,
                                          SearchContext ctx,
                                          ConstructionMetrics constructionMetrics,
                                          Path testDirectory,
                                          Supplier<List<QueryBenchmark>> benchmarks,
                                          List<GridListener> listeners) {
        int queryRuns = 2;
        System.out.format("%s: Using %s:%n", cs.getDataSet().getName(), cs.index);

        // Listeners validate their selections before any benchmark runs.
        listeners.forEach(l -> l.onSearchStart(ctx));
        QueryTester tester = new QueryTester(benchmarks.get(), testDirectory, cs.getDataSet().getName());

        for (var usePruning : ctx.search.usePruningGrid) {
            listeners.forEach(l -> l.onPruningStart(ctx, usePruning));
            for (var topK : ctx.search.topKGrid.keySet()) {
                listeners.forEach(l -> l.onTopKStart(ctx, usePruning, topK));
                for (var overquery : ctx.search.topKGrid.get(topK)) {
                    int rerankK = (int) (topK * overquery);

                    var results = tester.run(cs, topK, rerankK, usePruning, queryRuns);
                    // Merge construction-phase metrics into the runtime results so selections can see them.
                    constructionMetrics.appendTo(results);

                    var row = new QueryRow(usePruning, topK, overquery, rerankK, results);
                    listeners.forEach(l -> l.onQueryResult(ctx, row));
                }
                listeners.forEach(l -> l.onTopKEnd(ctx, usePruning, topK));
            }
        }
    }

    private static List<QueryBenchmark> setupBenchmarks(Map<String, List<String>> benchmarkSpec) {
        if (benchmarkSpec == null || benchmarkSpec.isEmpty()) {
            return List.of(
                    throughputBenchmark().displayAvgQps(),
                    LatencyBenchmark.createDefault(),
                    CountBenchmark.createDefault(),
                    AccuracyBenchmark.createDefault()
            );
        }

        List<QueryBenchmark> benchmarks = new ArrayList<>();

        // Ensure a deterministic ordering of the benchmarks regardless of how they are provided (by YAML, etc.)
        List<String> orderedTypes = List.of("throughput", "latency", "count", "accuracy");
        for (var benchType : orderedTypes) {
            if (!benchmarkSpec.containsKey(benchType)) {
                continue;
            }
            if (benchType.equals("throughput")) {
                var bench = throughputBenchmark();
                for (var stat : benchmarkSpec.get(benchType)) {
                    if (stat.equals("AVG")) {
                        bench = bench.displayAvgQps();
                    }
                    if (stat.equals("MEDIAN")) {
                        bench = bench.displayMedianQps();
                    }
                    if (stat.equals("MAX")) {
                        bench = bench.displayMaxQps();
                    }
                }
                benchmarks.add(bench);
            }

            if (benchType.equals("latency")) {
                var bench = LatencyBenchmark.createEmpty();
                for (var stat : benchmarkSpec.get(benchType)) {
                    if (stat.equals("AVG")) {
                        bench = bench.displayAvgLatency();
                    }
                    if (stat.equals("STD")) {
                        bench = bench.displayLatencySTD();
                    }
                    if (stat.equals("P999")) {
                        bench = bench.displayP999Latency();
                    }
                }
                benchmarks.add(bench);
            }

            if (benchType.equals("count")) {
                var bench = CountBenchmark.createEmpty();
                for (var stat : benchmarkSpec.get(benchType)) {
                    if (stat.equals("visited")) {
                        bench = bench.displayAvgNodesVisited();
                    }
                    if (stat.equals("expanded")) {
                        bench = bench.displayAvgNodesExpanded();
                    }
                    if (stat.equals("expanded base layer")) {
                        bench = bench.displayAvgNodesExpandedBaseLayer();
                    }
                }
                benchmarks.add(bench);
            }

            if (benchType.equals("accuracy")) {
                var bench = AccuracyBenchmark.createEmpty();
                for (var stat : benchmarkSpec.get(benchType)) {
                    if (stat.equals("recall")) {
                        bench = bench.displayRecall();
                    }
                    if (stat.equals("MAP")) {
                        bench = bench.displayMAP();
                    }
                }
                benchmarks.add(bench);
            }
        }

        return benchmarks;
    }

    /** @deprecated Use {@link #runAndCollectResults(DataSet, GridSpec)}, e.g. with {@link GridSpec#fromConfig}. */
    @Deprecated
    public static List<BenchResult> runAllAndCollectResults(
            DataSet ds,
            boolean enableIndexCache,
            List<Integer> mGrid,
            List<Integer> efConstructionGrid,
            List<Float> neighborOverflowGrid,
            List<Boolean> addHierarchyGrid,
            List<Boolean> refineFinalGraphGrid,
            List<? extends Set<FeatureId>> featureSets,
            List<Function<DataSet, CompressorParameters>> buildCompressors,
            List<Function<DataSet, CompressorParameters>> compressionGrid,
            Map<Integer, List<Double>> topKGrid,
            List<Boolean> usePruningGrid) throws IOException {
        var spec = GridSpec.fromGrids(addHierarchyGrid, refineFinalGraphGrid, mGrid, neighborOverflowGrid,
                efConstructionGrid, buildCompressors, featureSets,
                SearchConfig.builder()
                        .searchCompressors(compressionGrid)
                        .topKGrid(topKGrid)
                        .usePruningGrid(usePruningGrid)
                        .build(),
                enableIndexCache);
        return runAndCollectResults(ds, spec);
    }

    /** Fixed benchmark set for regression runs; the summarizer and CI comparisons depend on its metric headers. */
    private static List<QueryBenchmark> regressionBenchmarks() {
        return List.of(
                (diagnostic_level > 0 ?
                        ThroughputBenchmark.createDefault().withDiagnostics(getDiagnosticLevel()) :
                        ThroughputBenchmark.createDefault()),
                LatencyBenchmark.createDefault(),
                CountBenchmark.createDefault(),
                AccuracyBenchmark.createDefault(),
                CountBenchmark.createDefault()
        );
    }

    /**
     * Resolve a {@link VectorCompressor} from YAML {@link CompressorParameters}, with optional instrumentation.
     *
     * <p>This overload exists for reporting: when the compressor is constructed (i.e., cache miss), it records
     * the compressor build time as a quantization <em>compute</em> metric under either
     * {@code construction.index_quant_time_s.*} or {@code search.search_quant_time_s.*}, keyed by {@code quantType}
     * (e.g., {@code PQ}, {@code BQ}).</p>
     *
     * <p>We do <b>not</b> record load times. If a cached compressor is loaded, no compute metric is emitted
     * (value remains {@code null} and will be blank in CSV/console).</p>
     *
     * @param cp dataset-specific compressor parameters (YAML-derived)
     * @param ds dataset being benchmarked
     * @param metrics per-run construction metrics sink (may be null)
     * @param phase which phase to attribute compute time to (index construction vs search-time setup)
     * @param quantType YAML quantization type label (e.g., PQ/BQ); if null, no quant metric is recorded
     */
    private static VectorCompressor<?> getCompressor(CompressorParameters cp,
                                                     DataSet ds,
                                                     ConstructionMetrics metrics,
                                                     Phase phase,
                                                     String quantType) {

        // Core compute and save logic
        Supplier<VectorCompressor<?>> computeAndSaveAction = () -> {
            var start = System.nanoTime();
            var compressor = cp.computeCompressor(ds);
            System.out.format(java.util.Locale.ROOT, "%s: trained %s in %.2f s%n",
                    ds.getName(), compressor, (System.nanoTime() - start) / 1_000_000_000.0);

            if (cp.supportsCaching()) {
                saveToCache(cp.idStringFor(ds), compressor);
            }
            return compressor;
        };

        // Execute (with or without metrics)
        Supplier<VectorCompressor<?>> executionWrapper = () -> {
            if (metrics != null && quantType != null) {
                var h = (phase == Phase.INDEX) ? metrics.index(quantType) : metrics.search(quantType);
                return h.timeCompute(computeAndSaveAction::get);
            }
            return computeAndSaveAction.get();
        };

        // No-cache path
        if (!cp.supportsCaching()) {
            return executionWrapper.get();
        }

        // Cache path
        var fname = cp.idStringFor(ds);
        return cachedCompressors.computeIfAbsent(fname, __ -> {
            Path path = Paths.get(compressorCacheDir).resolve(fname);
            if (Files.exists(path)) {
                return loadFromCache(ds, cp, fname, path);
            }
            return executionWrapper.get();
        });
    }

    private static String compressorId(CompressorParameters params, DataSet ds) {
        if (params == CompressorParameters.NONE) return "None";
        return params.supportsCaching() ? params.idStringFor(ds) : quantTypeOf(params);
    }

    static CompressedVectors encodeForConstruction(VectorCompressor<?> compressor, RandomAccessVectorValues vectors,
                                                    ConstructionMetrics metrics) {
        return encodeForConstruction(compressor, vectors, metrics, PhysicalCoreExecutor.pool());
    }

    /** Encodes with {@code pool}, which sets how many threads the encoding uses. */
    static CompressedVectors encodeForConstruction(VectorCompressor<?> compressor, RandomAccessVectorValues vectors,
                                                    ConstructionMetrics metrics, java.util.concurrent.ForkJoinPool pool) {
        if (compressor == null) return null;
        String quantType = compressor instanceof AsymmetricHashing ? "ASH"
                : compressor instanceof ProductQuantization ? "PQ"
                : compressor instanceof AffineInt8Quantization ? "AINT8" : "BQ";
        return metrics.index(quantType).timeEncode(() -> compressor.encodeAll(vectors, pool));
    }

    // Load/save helpers for getCompressor
    private static VectorCompressor<?> loadFromCache(DataSet ds, CompressorParameters cp, String fname, Path path) {
        try (var readerSupplier = ReaderSupplierFactory.open(path);
             var rar = readerSupplier.get()) {
            // Each compressor type has its own on-disk format, so the parameters that saved it read it back.
            var compressor = cp.loadCompressor(rar);
            System.out.format("%s: %s loaded from %s%n", ds.getName(), compressor, fname);
            return compressor;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static void saveToCache(String fname, VectorCompressor<?> compressor) {
        try {
            Path path = Paths.get(compressorCacheDir).resolve(fname);
            Files.createDirectories(path.getParent());
            try (var writer = new BufferedRandomAccessWriter(path)) {
                compressor.write(writer, OnDiskGraphIndex.CURRENT_VERSION);
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    public static class ConfiguredSystem implements AutoCloseable {
        /** The float dataset, or null for an int8 system, which has {@link #byteDs}. */
        DataSet ds;
        private final ByteDataSet byteDs;
        private final QuerySet<?> queries;
        ImmutableGraphIndex index;
        CompressedVectors cv;
        Set<FeatureId> features;
        private final Supplier<RandomAccessVectorValues> exactVectors;
        private final boolean scoresFromIndex;
        private final String rerankingType;
        private final NVQVectors memoryReranker;
        private boolean queuedExecution;
        private int queryBatchSize = 8;
        private int queryRequestsPerWorker = 8;
        private io.github.jbellis.jvector.graph.similarity.QueryPreparer queryPreparer;
        /** True when {@link #queryPreparer} comes from the search codes rather than the index's own features. */
        private boolean preparedFromCodes;
        private java.util.concurrent.ExecutorService queuedQueryWorkers;
        private boolean closed;

        private Integer searchWorkers;

        /** Queued workers: the case's search.workers, else one per physical core the JVM can use. */
        public int queryWorkerCount() {
            return searchWorkers != null ? searchWorkers : queryWorkerCountForMachine();
        }

        /** Direct caller threads: the case's search.workers, else jvector.bench.queryThreads (0 = common pool). */
        public int directCallerThreads() {
            if (searchWorkers != null) return searchWorkers;
            int threads = Integer.getInteger("jvector.bench.queryThreads", 0);
            if (threads < 0) throw new IllegalArgumentException("queryThreads must be nonnegative");
            return threads;
        }

        /** Shared across this configured index's warmups and all query measurements. */
        public synchronized java.util.concurrent.ExecutorService queryWorkers() {
            if (closed) throw new IllegalStateException("Configured system is closed");
            if (queuedQueryWorkers == null) {
                int count = queryWorkerCount();
                // Drain tasks are reusable; an array queue avoids a linked queue
                // node allocation on every isolated query activation.
                queuedQueryWorkers = new java.util.concurrent.ThreadPoolExecutor(count, count,
                        0L, java.util.concurrent.TimeUnit.MILLISECONDS,
                        new java.util.concurrent.ArrayBlockingQueue<Runnable>(count),
                        new java.util.concurrent.ThreadPoolExecutor.AbortPolicy());
            }
            return queuedQueryWorkers;
        }

        /** Select before launching queries; workers and search-owned state are reused. */
        public synchronized void configureQueryExecution(String mode, int batchSize) {
            configureQueryExecution(mode, batchSize, null);
        }

        /** As above, with this case's search worker count, or null for the JVM-wide setting. */
        public synchronized void configureQueryExecution(String mode, int batchSize, Integer workers) {
            configureQueryExecution(mode, batchSize, workers, Math.max(8, batchSize));
        }

        /** As above, admitting {@code requestsPerWorker} queued queries per worker. */
        public synchronized void configureQueryExecution(String mode, int batchSize, Integer workers, int requestsPerWorker) {
            if (requestsPerWorker <= 0) throw new IllegalArgumentException("requestsPerWorker must be positive");
            if (queuedQueryWorkers != null && !java.util.Objects.equals(workers, searchWorkers))
                throw new IllegalStateException("Query workers are already running; configure workers before searching");
            searchWorkers = workers;
            if (closed) throw new IllegalStateException("Configured system is closed");
            if (!"direct".equals(mode) && !"queued".equals(mode))
                throw new IllegalArgumentException("Query execution must be direct or queued");
            if (batchSize <= 0 || batchSize == Integer.MAX_VALUE)
                throw new IllegalArgumentException("Query batch size must be positive and fit its histogram");
            queuedExecution = "queued".equals(mode);
            queryBatchSize = batchSize;
            queryRequestsPerWorker = requestsPerWorker;
            if (queuedExecution && queryPreparer == null) {
                queryPreparer = index.queryPreparer().orElse(null);
                // Indexes that score with stored or in-memory ASH codes prepare queries with those codes' model.
                if (queryPreparer == null && !scoresFromIndex) {
                    if (cv instanceof ASHVectors) queryPreparer = ((ASHVectors) cv).queryPreparer();
                    else if (cv instanceof MutableASHVectors) queryPreparer = ((MutableASHVectors) cv).queryPreparer();
                    preparedFromCodes = queryPreparer != null;
                }
            }
        }
        public boolean usesQueuedExecution() { return queuedExecution; }
        public int queryBatchSize() { return queryBatchSize; }
        public int queryRequestsPerWorker() { return queryRequestsPerWorker; }
        /** Queued queries admitted at once: requests per worker times workers, never less than one batch. */
        public int queryQueueCapacity() {
            return Math.max(queryBatchSize, Math.multiplyExact(queryRequestsPerWorker, queryWorkerCount()));
        }
        public io.github.jbellis.jvector.graph.similarity.QueryPreparer queryPreparer() { return queryPreparer; }

        /** The score provider for a query prepared by {@link #queryPreparer}. */
        public SearchScoreProvider scoreProviderFor(io.github.jbellis.jvector.graph.similarity.PreparedQuery prepared,
                                                    ImmutableGraphIndex.View view) {
            if (!preparedFromCodes) return ((ImmutableGraphIndex.ScoringView) view).scoreProviderFor(prepared, true);
            var query = prepared.queryVector();
            return rerankingType != null ? configuredScorer(query, prepared, view) : scoreProviderFor(query, prepared, view);
        }


        private final ExplicitThreadLocal<GraphSearcher> searchers = ExplicitThreadLocal.withInitial(() -> {
            var searcher = new GraphSearcher(index);
            // Benchmark knobs for the experimental adaptive stopping, off by default as in the library:
            // jvector.bench.adaptive=true turns it on; jvector.bench.adaptiveGamma sets its margin.
            String gamma = System.getProperty("jvector.bench.adaptiveGamma");
            boolean adaptive = Boolean.parseBoolean(System.getProperty("jvector.bench.adaptive", "false"));
            if (gamma != null) searcher.useAdaptiveTermination(adaptive, Float.parseFloat(gamma));
            else searcher.useAdaptiveTermination(adaptive);
            return searcher;
        });

        ConfiguredSystem(DataSet ds, ImmutableGraphIndex index, CompressedVectors cv, Set<FeatureId> features) {
            this(ds, index, cv, features, null, null);
        }

        ConfiguredSystem(DataSet ds, ImmutableGraphIndex index, CompressedVectors cv, Set<FeatureId> features,
                         String rerankingType, NVQVectors memoryReranker) {
            this.rerankingType = rerankingType;
            this.memoryReranker = memoryReranker;
            this.ds = ds;
            this.byteDs = null;
            this.index = index;
            this.cv = cv;
            this.features = features;
            this.scoresFromIndex = FeatureProviders.anyMatch(features, FeatureProvider::providesApproximateScoring);
            // File-backed sources borrow scratch storage; concurrent scorers need separate views.
            this.exactVectors = ds.getBaseRavv().threadLocalSupplier();
            this.queries = new FloatQuerySet(this, ds);
        }

        /** An int8 system: exact scoring of the int8 vectors stored inline in {@code index}, without compression. */
        ConfiguredSystem(ByteDataSet ds, ImmutableGraphIndex index, Set<FeatureId> features) {
            this.rerankingType = null;
            this.memoryReranker = null;
            this.ds = null;
            this.byteDs = ds;
            this.index = index;
            this.cv = null;
            this.features = features;
            this.scoresFromIndex = false;
            this.exactVectors = null;
            this.queries = new Int8QuerySet(ds);
        }

        /** This system's queries and how to score them, in its dataset's vector type. */
        public QuerySet<?> queries() {
            return queries;
        }

        /** Top-K searches stop adaptively, reading scores as distances under the dataset's similarity function. */
        private VectorSimilarityFunction adaptiveSimilarity() {
            return ds.getSimilarityFunction();
        }

        /** Metadata from the same ASH model used for query scoring. */
        public AsymmetricHashing ashQueryProjectionModel() {
            if (features.contains(FeatureId.FUSED_ASH) && index instanceof OnDiskGraphIndex) {
                var feature = ((OnDiskGraphIndex) index).getFeatures().get(FeatureId.FUSED_ASH);
                return feature instanceof FusedASH ? ((FusedASH) feature).getASH() : null;
            }
            if (cv instanceof ASHVectors) return ((ASHVectors) cv).getCompressor();
            return cv instanceof MutableASHVectors ? ((MutableASHVectors) cv).getCompressor() : null;
        }

        private VectorCompressor<?> fusedCompressor() {
            if (index instanceof OnDiskGraphIndex) {
                var disk = (OnDiskGraphIndex) index;
                var ash = disk.getFeatures().get(FeatureId.FUSED_ASH);
                if (ash instanceof FusedASH) return ((FusedASH) ash).getASH();
                var pq = disk.getFeatures().get(FeatureId.FUSED_PQ);
                if (pq instanceof FusedPQ) return ((FusedPQ) pq).getPQ();
            }
            return null;
        }

        public SearchScoreProvider scoreProviderFor(VectorFloat<?> queryVector, ImmutableGraphIndex.View view) {
            return rerankingType != null ? configuredScorer(queryVector, null, view) : scoreProviderFor(queryVector, null, view);
        }

        /** The search codes' score function: from the prepared query when there is one, else from the raw query. */
        private ScoreFunction.ApproximateScoreFunction codesScore(VectorFloat<?> query,
                                                                  io.github.jbellis.jvector.graph.similarity.PreparedQuery prepared) {
            if (prepared == null) return cv.precomputedScoreFunctionFor(query, ds.getSimilarityFunction());
            return cv instanceof ASHVectors ? ((ASHVectors) cv).scoreFunctionFor(prepared)
                    : ((MutableASHVectors) cv).scoreFunctionFor(prepared);
        }

        private SearchScoreProvider scoreProviderFor(VectorFloat<?> queryVector,
                                                     io.github.jbellis.jvector.graph.similarity.PreparedQuery prepared,
                                                     ImmutableGraphIndex.View view) {
            var scoringView = (ImmutableGraphIndex.ScoringView) view;
            ScoreFunction.ApproximateScoreFunction asf;
            if (scoresFromIndex) {
                asf = scoringView.approximateScoreFunctionFor(queryVector, ds.getSimilarityFunction());
            } else {
                // if we're not compressing then just use the exact score function
                if (cv == null) {
                    var exact = DefaultSearchScoreProvider.exact(queryVector, ds.getSimilarityFunction(), exactVectors.get());
                    return DefaultSearchScoreProvider.forSimilarity(exact.scoreFunction(), null, adaptiveSimilarity());
                }

                asf = codesScore(queryVector, prepared);
            }
            var rr = scoringView.rerankerFor(queryVector, ds.getSimilarityFunction());
            return new DefaultSearchScoreProvider(asf, rr, adaptiveSimilarity());
        }

        private SearchScoreProvider configuredScorer(VectorFloat<?> query,
                                                     io.github.jbellis.jvector.graph.similarity.PreparedQuery prepared,
                                                     ImmutableGraphIndex.View view) {
            var similarity = ds.getSimilarityFunction();
            var diskView = view instanceof OnDiskGraphIndex.View ? (OnDiskGraphIndex.View) view : null;
            ScoreFunction score;
            if (scoresFromIndex) {
                score = diskView.approximateScoreFunctionFor(query, similarity);
            } else if (cv != null) {
                score = codesScore(query, prepared);
            } else {
                score = diskView == null
                        ? DefaultSearchScoreProvider.exact(query, similarity, exactVectors.get()).scoreFunction()
                        : diskView.rerankerFor(query, similarity);
            }

            ScoreFunction.ExactScoreFunction reranker = null;
            if ("FP32".equals(rerankingType)) {
                var vectors = diskView == null ? exactVectors.get() : diskView;
                reranker = vectors.rerankerFor(query, similarity);
            } else if ("NVQ".equals(rerankingType)) {
                if (diskView == null) {
                    reranker = memoryReranker.scoreFunctionFor(query, similarity)::similarityTo;
                } else {
                    var nvq = (NVQ) ((OnDiskGraphIndex) index).getFeatures().get(FeatureId.NVQ_VECTORS);
                    reranker = nvq.rerankerFor(query, similarity, diskView);
                }
            } else if ("AINT8".equals(rerankingType)) {
                var aint8 = (InlineAffineInt8Vectors) ((OnDiskGraphIndex) index).getFeatures()
                        .get(FeatureId.INLINE_AINT8_VECTORS);
                reranker = aint8.rerankerFor(query, similarity, diskView);
            }
            return new DefaultSearchScoreProvider(score, reranker, adaptiveSimilarity());
        }

        public GraphSearcher getSearcher() {
            return searchers.get();
        }

        /** The dataset, float or int8. */
        public BaseDataSet getDataSet() {
            return ds != null ? ds : byteDs;
        }

        @Override
        public synchronized void close() throws Exception {
            closed = true;
            try {
                if (queuedQueryWorkers != null) {
                    queuedQueryWorkers.shutdown();
                    boolean interrupted = false;
                    try {
                        while (!queuedQueryWorkers.isTerminated()) {
                            try { queuedQueryWorkers.awaitTermination(Long.MAX_VALUE, java.util.concurrent.TimeUnit.NANOSECONDS); }
                            catch (InterruptedException e) { interrupted = true; }
                        }
                    } finally { if (interrupted) Thread.currentThread().interrupt(); }
                }
            } finally {
                searchers.close();
            }
        }
    }

    // Helper that maps YAML-derived CompressorParameters to a stable label
    private static String quantTypeOf(CompressorParameters cp) {
        if (cp == null || cp == CompressorParameters.NONE) return null;
        if (cp instanceof CompressorParameters.PQParameters) return "PQ";
        if (cp instanceof CompressorParameters.BQParameters) return "BQ";
        if (cp instanceof CompressorParameters.ASHParameters) return "ASH";
        if (cp instanceof CompressorParameters.NVQParameters) return "NVQ";
        if (cp instanceof CompressorParameters.AINT8Parameters) return "AINT8";
        // Unknown/unsupported type for quant timing purposes
        return null;
    }
}
