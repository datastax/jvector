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

import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.example.benchmarks.datasets.DataSet;
import io.github.jbellis.jvector.example.util.OnDiskGraphIndexCache;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.example.util.CompressorParameters;
import io.github.jbellis.jvector.graph.VectorAccess;
import io.github.jbellis.jvector.graph.VectorMean;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskParallelGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.RandomAccessOnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.quantization.AffineInt8Vectors;
import io.github.jbellis.jvector.quantization.BQVectors;
import io.github.jbellis.jvector.quantization.CompressedVectors;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.quantization.VectorCompressor;
import io.github.jbellis.jvector.util.ParallelCopies;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;

/**
 * Builds the graph from PQ-, BQ- or ASH-encoded vectors while writing each feature set to disk. Feature sets
 * already in the index cache are loaded, and only the rest are built.
 */
final class CompressedOnDiskBuild implements IndexBuildStrategy {
    private final OnDiskGraphIndexCache cache;
    private final Path workDirectory;
    private VectorCompressor<?> buildCompressor;
    private final Supplier<VectorCompressor<?>> buildCodec;
    private final ConstructionMetrics constructionMetrics;
    private final Supplier<VectorCompressor<?>> fusedCompressor;
    private final String cacheIdentity;
    /** Traversal codes stored with the indexes that do not fuse them, loaded as each index is opened. */
    private final Map<Set<FeatureId>, StoredCodes.Loaded> storedCodes = new LinkedHashMap<>();

    /** @param constructionMetrics construction metrics sink, or null when not reporting */
    CompressedOnDiskBuild(OnDiskGraphIndexCache cache,
                          Path workDirectory,
                          VectorCompressor<?> buildCompressor,
                          ConstructionMetrics constructionMetrics) {
        this(cache, workDirectory, buildCompressor, constructionMetrics, null, null, null);
    }

    CompressedOnDiskBuild(OnDiskGraphIndexCache cache, Path workDirectory, Supplier<VectorCompressor<?>> buildCodec,
                          ConstructionMetrics constructionMetrics, Supplier<VectorCompressor<?>> fusedCompressor,
                          String cacheIdentity) {
        this(cache, workDirectory, null, constructionMetrics, buildCodec, fusedCompressor, cacheIdentity);
    }

    private CompressedOnDiskBuild(OnDiskGraphIndexCache cache, Path workDirectory, VectorCompressor<?> buildCompressor,
                                  ConstructionMetrics constructionMetrics, Supplier<VectorCompressor<?>> buildCodec,
                                  Supplier<VectorCompressor<?>> fusedCompressor, String cacheIdentity) {
        this.buildCodec = buildCodec;
        this.fusedCompressor = fusedCompressor;
        this.cacheIdentity = cacheIdentity;
        this.cache = cache;
        this.workDirectory = workDirectory;
        this.buildCompressor = buildCompressor;
        this.constructionMetrics = constructionMetrics;
    }

    VectorCompressor<?> buildCompressor() {
        return buildCompressor;
    }

    /** Whether {@code features} keep traversal codes in the index records, so none are stored beside it. */
    private static boolean fusesCodes(Set<FeatureId> features) {
        return FeatureProviders.anyMatch(features, FeatureProvider::providesApproximateScoring);
    }

    /** Opens the traversal codes stored beside {@code indexFile}, if it does not fuse them and has any. */
    private void loadStoredCodes(Set<FeatureId> features, Path indexFile, ImmutableGraphIndex index) throws IOException {
        if (fusesCodes(features)) return;
        var loaded = StoredCodes.load(indexFile, index.getIdUpperBound());
        if (loaded != null) storedCodes.put(features, loaded);
    }

    /** Writes the build's codes beside an index that does not fuse them, and removes stale codes otherwise. */
    private void storeCodes(Set<FeatureId> features, CompressedVectors codes, Path indexFile, boolean builtByIndex)
            throws IOException {
        if (fusesCodes(features) || !StoredCodes.supports(codes, builtByIndex)) {
            StoredCodes.delete(indexFile);
            return;
        }
        double seconds = StoredCodes.write(codes, indexFile);
        if (constructionMetrics != null) {
            constructionMetrics.codesWriteTimeS = (constructionMetrics.codesWriteTimeS == null ? 0
                    : constructionMetrics.codesWriteTimeS) + seconds;
        }
    }

    @Override
    public BuiltIndexes build(List<? extends Set<FeatureId>> featureSets, BuildConfig build, DataSet ds) throws IOException {
        Map<Set<FeatureId>, ImmutableGraphIndex> indexes = new LinkedHashMap<>();
        Map<Set<FeatureId>, Path> files = new LinkedHashMap<>();

        // If cache is disabled, we use the (tmp) workDirectory as the output
        Path outputDir = cache.isEnabled() ? cache.cacheDir().toAbsolutePath() : workDirectory;

        storedCodes.clear();
        List<Set<FeatureId>> missing = new ArrayList<>();
        // Map feature sets to their cache handles for the build phase
        Map<Set<FeatureId>, OnDiskGraphIndexCache.WriteHandle> handles = new LinkedHashMap<>();

        try {
            int baseCount = ds.getBaseRavv().size(), dimension = ds.getDimension();
            for (Set<FeatureId> fs : featureSets) {
                int nvq = fs.contains(FeatureId.NVQ_VECTORS) ? NVQProvider.subvectors(dimension) : 0;
                var key = cacheIdentity == null
                        ? cache.key(ds.getName(), ds.getSimilarityFunction(), fs, build.M, build.efConstruction, build.neighborOverflow, build.alpha,
                                build.addHierarchy, build.refineFinalGraph, buildCompressor, baseCount, dimension, nvq)
                        : cache.keyWithCompressorId(ds.getName(), ds.getSimilarityFunction(), fs, build.M, build.efConstruction, build.neighborOverflow,
                                build.alpha, build.addHierarchy, build.refineFinalGraph, cacheIdentity,
                                baseCount, dimension, nvq);
                key = key.withUpperLayerDegree(build.upperLayerDegree);
                var cached = cache.tryLoad(key);

                if (cached.isPresent()) {
                    System.out.printf("%s: Using cached graph index for %s%n", key.datasetName, fs);
                    indexes.put(fs, cached.get());
                    files.put(fs, cache.resolve(key).finalPath);
                    loadStoredCodes(fs, cache.resolve(key).finalPath, cached.get());
                } else {
                    missing.add(fs);
                    if (cache.isEnabled()) {
                        var handle = cache.beginWrite(key, OnDiskGraphIndexCache.Overwrite.ALLOW);
                        // Log cache miss / build start
                        System.out.printf("%s: Building graph index (cached enabled) for %s%n", key.datasetName, fs);
                        // Prepare the atomic write handle immediately
                        handles.put(fs, handle);
                    } else {
                        System.out.printf("%s: Building graph index (cache disabled) for %s%n", key.datasetName, fs);
                    }
                }
            }

            Double buildTimeS = missing.isEmpty() ? null
                    : buildMissing(missing, build, ds, outputDir, handles, indexes, files);
            // Opened after the reopen timer, so their load time is reported on its own.
            for (var fs : missing) loadStoredCodes(fs, files.get(fs), indexes.get(fs));
            // A streaming index built its codes as vectors arrived, from a model it may have trained itself.
            if (build.streaming) storedCodes.replaceAll((fs, loaded) -> loaded.builtByIndex());
            return new BuiltIndexes(indexes, files, buildTimeS, new LinkedHashMap<>(storedCodes));
        } catch (IOException | RuntimeException e) {
            // A failed build must release cached readers and discard uncommitted writes.
            for (var handle : handles.values()) {
                try {
                    handle.close();
                    StoredCodes.delete(handle.writePath());
                }
                catch (IOException suppressed) { e.addSuppressed(suppressed); }
            }
            for (var index : indexes.values()) {
                try { index.close(); }
                catch (IOException suppressed) { e.addSuppressed(suppressed); }
            }
            throw e;
        }
    }

    /** Builds one graph for {@code featureSets}, loads each written index into {@code indexes}, and returns the build time. */
    private double buildMissing(List<Set<FeatureId>> featureSets,
                                BuildConfig build,
                                DataSet ds,
                                Path outputDir,
                                Map<Set<FeatureId>, OnDiskGraphIndexCache.WriteHandle> handles,
                                Map<Set<FeatureId>, ImmutableGraphIndex> indexes,
                                Map<Set<FeatureId>, Path> files) throws IOException
    {
        Files.createDirectories(outputDir);

        if (build.indexType != null) {
            // A cold streaming index fixes its own model; a warm one inherits the construction model.
            boolean coldStream = build.streaming && build.coldStartSize != null && build.coldStartSize > 0;
            buildCompressor = buildCodec == null || coldStream ? null
                    : GraphBuilderFactory.inConstructionPool(build, buildCodec::get);
            double seconds = buildAndFlush(featureSets, build, ds, outputDir, handles);
            long reopenStart = System.nanoTime();
            reopen(featureSets, outputDir, handles, indexes, files);
            if (constructionMetrics != null) constructionMetrics.reopenTimeS = (System.nanoTime() - reopenStart) / 1e9;
            return seconds;
        }

        var floatVectors = ds.getBaseRavv();

        String quantType = buildCompressor instanceof ProductQuantization ? "PQ"
                : buildCompressor instanceof AsymmetricHashing ? "ASH"
                : buildCompressor instanceof AffineInt8Quantization ? "AINT8" : "BQ";
        VectorMean mean = featureSets.stream().anyMatch(f -> f.contains(FeatureId.NVQ_VECTORS))
                ? new VectorMean(floatVectors.size(), floatVectors.dimension()) : null;
        var encodingVectors = mean == null ? floatVectors : mean.duringScan(floatVectors);
        var encoded = constructionMetrics == null ? buildCompressor.encodeAll(encodingVectors)
                : constructionMetrics.index(quantType).timeEncode(() -> buildCompressor.encodeAll(encodingVectors));
        if (!(encoded instanceof PQVectors) && !(encoded instanceof BQVectors) && !(encoded instanceof ASHVectors)
                && !(encoded instanceof AffineInt8Vectors))
            throw new IllegalArgumentException("Disk construction supports PQ, BQ, ASH or AINT8 build compression");
        var inputMean = mean != null && mean.isComplete() ? mean.mean() : null;
        PQVectors pq = encoded instanceof PQVectors ? (PQVectors) encoded : null;
        ASHVectors ash = encoded instanceof ASHVectors ? (ASHVectors) encoded : null;
        for (var features : featureSets) for (var id : features) FeatureProviders.require(id).checkCompressedBuild(encoded);
        boolean allSymmetric = ash != null && "symmetric-all".equals(
                System.getProperty("jvector.bench.ashConstruction", "symmetric-all"));
        // Compressed scores only guide construction; searches rerank with a feature's stored vectors.
        if (featureSets.stream().noneMatch(fs -> FeatureProviders.anyMatch(fs, FeatureProvider::providesRerankVectors))) {
            throw new IllegalStateException("Bench looks for an NVQ_VECTORS, INLINE_AINT8_VECTORS or INLINE_VECTORS feature set for scoring compressed builds.");
        }
        long providerStart = System.nanoTime();
        var bsp = GraphBuilderFactory.compressedScores(encoded, ds.getSimilarityFunction(), floatVectors);
        var builder = GraphBuilderFactory.forCompressed(bsp, floatVectors.dimension(), build);
        System.out.printf("Build score provider setup: %.6f seconds%n", (System.nanoTime() - providerStart) / 1e9);

        long startTime, insertionEnd, cleanupEnd;
        // The builder does not close the provider passed to it; both are closed here, the builder first.
        try (bsp; builder) {
            Map<Set<FeatureId>, RandomAccessOnDiskGraphIndexWriter> writers = new LinkedHashMap<>();
            Map<Set<FeatureId>, FeatureWriteContext> contexts = new LinkedHashMap<>();
            Map<Set<FeatureId>, Path> graphPaths = new LinkedHashMap<>();
            int n = 0;
            try {
                for (var features : featureSets) {
                    // if we are using index caching, use cache names instead of tmp names for index files....
                    Path graphPath;
                    if (handles.containsKey(features)) {
                        graphPath = handles.get(features).writePath();
                    } else {
                        graphPath = outputDir.resolve("graph" + n++);
                    }
                    var ctx = FeatureProviders.configureWriter(features, builder.getGraph(), graphPath, floatVectors, pq, ash,
                            inputMean, constructionMetrics, null, GraphBuilderFactory.constructionThreads(build), build.pageAlignment,
                            ds.getSimilarityFunction());
                    writers.put(features, ctx.buildWriter());
                    contexts.put(features, ctx);
                    graphPaths.put(features, graphPath);
                }
            } catch (IOException | RuntimeException e) {
                // Close the writers opened so far rather than leak their files when a later one fails.
                for (var writer : writers.values()) {
                    try { writer.close(); }
                    catch (IOException suppressed) { e.addSuppressed(suppressed); }
                }
                throw e;
            }

            // The parallel writer calls final suppliers from its workers, so original-vector features
            // can be encoded after cleanup. The sequential writer calls them on one thread, so it keeps
            // encoding on the insertion threads and writing each node's features inline.
            boolean deferFeatures = writers.values().stream()
                    .allMatch(writer -> writer instanceof OnDiskParallelGraphIndexWriter);
            startTime = System.nanoTime();
            if (ds.useDatasetPrefetching()) {
                VectorAccess.forEach(floatVectors, PhysicalCoreExecutor.pool(), (node, vector) -> {
                    if (!deferFeatures) writeInlineStates(writers, contexts, node, vector);
                    if (allSymmetric) builder.addGraphNode(node, bsp.searchProviderFor(node));
                    else builder.addGraphNode(node, vector);
                });
            } else {
                var vv = floatVectors.threadLocalSupplier();
                ParallelCopies.forEachAndWait(PhysicalCoreExecutor.pool(), vv, 0, floatVectors.size(), node -> {
                    var vector = vv.get().getVector(node);
                    if (!deferFeatures) writeInlineStates(writers, contexts, node, vector);
                    if (allSymmetric) builder.addGraphNode(node, bsp.searchProviderFor(node));
                    else builder.addGraphNode(node, vector);
                });
            }
            insertionEnd = System.nanoTime();
            builder.cleanup();
            cleanupEnd = System.nanoTime();

            // With deferred features, supply every feature so the parallel writer emits complete records.
            writers.entrySet().stream().parallel().forEach(entry -> {
                var writer = entry.getValue();
                var ctx = contexts.get(entry.getKey());
                try (var vectors = new FinalWriteVectors(floatVectors);
                     var view = builder.getGraph().getView();
                     var closeWriter = writer) {
                    writer.write(ctx.completedSuppliers(view, deferFeatures ? vectors::get : null));
                } catch (IOException e) {
                    throw new UncheckedIOException(e);
                }
            });
            for (var entry : graphPaths.entrySet()) storeCodes(entry.getKey(), encoded, entry.getValue(), false);
        }
        double totalTime = (System.nanoTime() - startTime) / 1_000_000_000.0;
        System.out.printf("Graph phases: insertion=%.6f cleanup=%.6f flush=%.6f seconds%n",
                (insertionEnd-startTime)/1e9, (cleanupEnd-insertionEnd)/1e9,
                (System.nanoTime()-cleanupEnd)/1e9);
        System.out.format("Build and write %s in %ss%n", featureSets, totalTime);

        reopen(featureSets, outputDir, handles, indexes, files);
        return totalTime;
    }

    /** Builds the topology before preparing search features and writing the disk index. */
    private double buildAndFlush(List<Set<FeatureId>> featureSets, BuildConfig build, DataSet ds, Path outputDir,
                                 Map<Set<FeatureId>, OnDiskGraphIndexCache.WriteHandle> handles) throws IOException {
        var vectors = ds.getBaseRavv();
        long start;
        ImmutableGraphIndex builtGraph;
        CompressedVectors encoded;
        VectorMean mean;
        VectorFloat<?> streamedMean = null;
        RandomAccessVectorValues buildVectors;
        // A streamed index's builder, closed once its graph is written: that releases the index's copies of the vectors.
        GraphIndexBuilder streamedBuilder = null;
        if (build.streaming) {
            // Streamed as a database's writes arrive, then flushed: the index's own graph and codes are written,
            // and NVQ centers with the mean the index kept as vectors arrived.
            mean = null;
            buildVectors = vectors;
            var params = build.buildCompressor == null ? CompressorParameters.NONE : build.buildCompressor.apply(ds);
            var model = buildCompressor;
            boolean nvq = featureSets.stream().anyMatch(features -> features.contains(FeatureId.NVQ_VECTORS));
            start = System.nanoTime();
            var index = StreamingBuild.stream(build, ds, params, () -> model, nvq);
            builtGraph = index.graph();
            streamedBuilder = index.builder();
            encoded = index.writtenCodes();
            streamedMean = index.mean();
        } else {
            mean = featureSets.stream().anyMatch(features -> features.contains(FeatureId.NVQ_VECTORS))
                    ? new VectorMean(vectors.size(), vectors.dimension()) : null;
            buildVectors = mean == null ? vectors : mean.duringScan(vectors);
            encoded = Grid.encodeForConstruction(buildCompressor, buildVectors, constructionMetrics,
                    GraphBuilderFactory.constructionPool(build));
            start = System.nanoTime();
            builtGraph = GraphBuilderFactory.buildGraph(ds, build, encoded);
        }
        try (var graph = builtGraph; var closeAfterWrite = streamedBuilder) {
            double buildSeconds = (System.nanoTime() - start) / 1e9;
            var codec = fusedCompressor == null ? null
                    : GraphBuilderFactory.inConstructionPool(build, fusedCompressor::get);
            CompressedVectors searchCodes = codec == null ? null : codec == buildCompressor
                    ? encoded
                    : Grid.encodeForConstruction(codec, mean != null && !mean.isComplete() ? buildVectors : vectors,
                            constructionMetrics, GraphBuilderFactory.constructionPool(build));
            var inputMean = streamedMean != null ? streamedMean : mean != null && mean.isComplete() ? mean.mean() : null;
            double flushSeconds = 0;
            int n = 0;
            for (var features : featureSets) {
                Path path = handles.containsKey(features) ? handles.get(features).writePath() : outputDir.resolve("graph" + n++);
                var ctx = FeatureProviders.configureWriter(features, graph, path, vectors,
                        searchCodes instanceof PQVectors ? (PQVectors) searchCodes : null,
                        searchCodes instanceof ASHVectors ? (ASHVectors) searchCodes : null,
                        inputMean, constructionMetrics, build.writerMode, GraphBuilderFactory.constructionThreads(build),
                        build.pageAlignment, ds.getSimilarityFunction());
                start = System.nanoTime();
                try (var progress = PhaseProgress.timed("Index write " + features);
                     var input = new FinalWriteVectors(vectors);
                     var view = graph.getView();
                     var writer = ctx.buildWriter()) {
                    writer.write(ctx.completedSuppliers(view, input::get));
                }
                // An index without fused codes keeps the build's codes beside it, as a deployed index would.
                storeCodes(features, encoded, path, build.streaming);
                flushSeconds += (System.nanoTime() - start) / 1e9;
            }
            double totalTime = buildSeconds + flushSeconds;
            if (constructionMetrics != null) {
                constructionMetrics.graphBuildTimeS = buildSeconds;
                constructionMetrics.flushTimeS = flushSeconds;
            }
            return totalTime;
        }
    }

    private void reopen(List<Set<FeatureId>> featureSets, Path outputDir,
                        Map<Set<FeatureId>, OnDiskGraphIndexCache.WriteHandle> handles,
                        Map<Set<FeatureId>, ImmutableGraphIndex> indexes,
                        Map<Set<FeatureId>, Path> files) throws IOException {
        // Commit the index to cache atomically, after the codes stored with it, so a committed index never
        // sits beside codes from an earlier build.
        for (var entry : handles.entrySet()) {
            System.out.printf("Committing %s build to graph index cache...%n", entry.getKey());
            var handle = entry.getValue();
            if (Files.exists(StoredCodes.pathFor(handle.writePath()))) StoredCodes.move(handle.writePath(), handle.finalPath());
            else StoredCodes.delete(handle.finalPath());
            handle.commit();
        }

        // open indexes and capture per-feature-set file sizes
        int n = 0;
        for (var features : featureSets) {
            Path loadPath = handles.containsKey(features)
                    ? handles.get(features).finalPath()
                    : outputDir.resolve("graph" + n++);

            indexes.put(features, OnDiskGraphIndex.load(ReaderSupplierFactory.open(loadPath)));
            files.put(features, loadPath);
        }
    }

    /// Write one node's original-vector features to every writer during insertion. The borrowed
    /// vector is encoded and written before the caller advances to another vector.
    private static void writeInlineStates(
            Map<Set<FeatureId>, RandomAccessOnDiskGraphIndexWriter> writers,
            Map<Set<FeatureId>, FeatureWriteContext> contexts,
            int node, VectorFloat<?> vector) {
        writers.forEach((features, writer) -> {
            var states = new EnumMap<FeatureId, Feature.State>(FeatureId.class);
            contexts.get(features).vectorSuppliers().forEach((id, supplier) -> states.put(id, supplier.apply(vector)));
            try { writer.writeFeaturesInline(node, states); }
            catch (IOException e) { throw new UncheckedIOException(e); }
        });
    }
}
