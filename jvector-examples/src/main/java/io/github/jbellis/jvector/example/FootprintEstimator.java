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

import io.github.jbellis.jvector.example.benchmarks.datasets.DataSet;
import io.github.jbellis.jvector.example.benchmarks.datasets.SimpleDataSet;
import io.github.jbellis.jvector.example.yaml.MultiConfig;
import io.github.jbellis.jvector.graph.disk.DiskFootprint;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.quantization.VectorCompressor;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import io.github.jbellis.jvector.disk.BufferedRandomAccessWriter;
import io.github.jbellis.jvector.example.util.CompressorParameters;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.quantization.CompressedVectors;

import java.io.IOException;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.Function;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Estimates the disk space of the graphs a BenchYAML config builds, for a dataset of a given size, without
 * the dataset and without building anything.
 *
 * <p>Usage: {@code FootprintEstimator <config.yml> <dimension> <vectorCount> [similarity]}. The config is a
 * path or a name under {@code yaml-configs/index-parameters/}; similarity defaults to COSINE. One entry is
 * printed per index the config builds and searches.</p>
 *
 * <p>Each index is a graph file and, when search scores with PQ, ASH or BQ codes that are not fused into the
 * graph, the compressed vectors stored beside it. Models (PQ codebooks, ASH and NVQ parameters) are trained on a small random sample of the given
 * dimension: their sizes depend on their shape, not on the data. Upper layers take their expected sizes,
 * so the estimate differs from a built graph only by the random spread of node levels, well under 1% of
 * the file for any realistic size.</p>
 */
public final class FootprintEstimator {
    /** Vectors the models are trained on; enough for 256 PQ clusters. */
    static final int SAMPLE_SIZE = 2048;

    private FootprintEstimator() {}

    /** One index of the sweep: a graph file and, when search uses unfused compression, its compressed vectors. */
    static final class Estimate {
        final BuildConfig build;
        final Set<FeatureId> features;
        /** The model the graph is built with, or "none" for full precision. */
        final String buildCompression;
        /** The model searches score with, or "none" for full precision. */
        final String searchCompression;
        /** Null for an in-memory index, which writes no graph file. */
        final DiskFootprint footprint;
        /**
         * Bytes of the compressed vectors written apart from the graph ({@link CompressedVectors#write}):
         * the model and one code per vector. Zero when search uses full precision or the graph's fused codes.
         */
        final long codesBytes;
        /** Why this combination is not built, or null for a valid index. */
        final String invalid;
        /** Estimated heap and page cache; null for a combination that is not built. */
        RamFootprint ram;

        Estimate(BuildConfig build, Set<FeatureId> features, String buildCompression, String searchCompression,
                 DiskFootprint footprint, long codesBytes, String invalid) {
            this.invalid = invalid;
            this.build = build;
            this.features = features;
            this.buildCompression = buildCompression;
            this.searchCompression = searchCompression;
            this.footprint = footprint;
            this.codesBytes = codesBytes;
        }

        /** Graph file plus compressed vectors. */
        long totalBytes() {
            return (footprint == null ? 0 : footprint.totalBytes()) + codesBytes;
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 3 || args.length > 4) {
            System.err.println("Usage: FootprintEstimator <config.yml> <dimension> <vectorCount> [COSINE|DOT_PRODUCT|EUCLIDEAN]");
            System.exit(1);
        }
        var config = MultiConfig.getConfig(args[0]);
        int dimension = Integer.parseInt(args[1]);
        int count = Integer.parseInt(args[2]);
        var similarity = args.length == 4 ? VectorSimilarityFunction.valueOf(args[3]) : VectorSimilarityFunction.COSINE;

        var estimates = estimate(config, dimension, count, similarity);
        System.out.printf("%n%s: %,d vectors of dimension %d, %s, format version %d%n",
                args[0], count, dimension, similarity, OnDiskGraphIndex.CURRENT_VERSION);
        System.out.printf("BLAS/LAPACK for ASH training: %s (%s)%n%n", NativeTrainingProbe.implementations(),
                NativeTrainingProbe.usesNativeLibrary() ? "native library, its memory measured"
                        : "pure Java, no native training memory; installing OpenBLAS or MKL changes this");
        for (var e : estimates) {
            System.out.println(describe(e.build));
            System.out.println("  build compression  " + e.buildCompression);
            System.out.println("  search compression " + e.searchCompression);
            System.out.println("  features           " + e.features);
            if (e.invalid != null) {
                System.out.println("  not built: " + e.invalid + "\n");
                continue;
            }
            if (e.footprint == null) {
                System.out.println("  in-memory index: no graph file");
            } else {
                var f = e.footprint;
                System.out.printf("  graph file %s: header %s, base layer %s (%s), upper layers %s, fused sources %s, separated %s, footer %s%n",
                        bytes(f.totalBytes()), bytes(f.headerBytes), bytes(f.baseLayerBytes), f.recordLayout,
                        bytes(f.upperLayerBytes), bytes(f.fusedSourceBytes), bytes(f.separatedBytes), bytes(f.footerBytes));
            }
            if (e.codesBytes > 0) {
                System.out.printf("  compressed vectors %s (stored apart from the graph)%n", bytes(e.codesBytes));
            }
            System.out.printf("  disk total %s (%,d bytes)%n", bytes(e.totalBytes()), e.totalBytes());
            var r = e.ram;
            System.out.printf("  RAM, build peak %s, the larger of%n", bytes(r.buildPeakBytes()));
            System.out.printf("    training %s: source vectors %s%s, model training %s heap + %s native%n",
                    bytes(r.trainingPhaseBytes()), bytes(r.rawVectorBytes),
                    config.useDatasetPrefetching ? " (prefetched from disk)" : "", bytes(r.trainingBytes),
                    bytes(r.nativeTrainingBytes));
            System.out.printf("    construction %s: source vectors %s, build codes %s, graph %s, writer models %s,"
                            + " scratch %s (%s x %d threads)%n",
                    bytes(r.constructionPhaseBytes()), bytes(r.rawVectorBytes),
                    bytes(r.buildCodeBytes), bytes(r.buildGraphBytes), bytes(r.writerModelBytes),
                    bytes(r.buildScratchPerThread * r.buildThreads), bytes(r.buildScratchPerThread), r.buildThreads);
            String searchScratch = String.format("scratch %s (%s x %d threads)",
                    bytes(r.searchScratchPerThread * r.searchThreads), bytes(r.searchScratchPerThread), r.searchThreads);
            if (e.footprint == null) {
                System.out.printf("  RAM, search heap %s: in-memory graph and vectors %s, search codes %s, %s%n%n",
                        bytes(r.searchHeapBytes()), bytes(r.inMemoryIndexBytes), bytes(r.searchCodeBytes), searchScratch);
            } else {
                System.out.printf("  RAM, search heap %s: index %s, search codes %s, %s; page cache to hold the index %s%n%n",
                        bytes(r.searchHeapBytes()), bytes(r.indexBytes), bytes(r.searchCodeBytes), searchScratch,
                        bytes(r.pageCacheBytes));
            }
        }
    }

    /** One estimate per distinct index the config builds and searches, in sweep order. */
    static List<Estimate> estimate(MultiConfig config, int dimension, int count, VectorSimilarityFunction similarity)
            throws IOException {
        var spec = GridSpec.fromConfig(config);
        var models = new Models(sample(dimension, similarity));
        var scratch = new ScratchProbe();
        var training = new TrainingProbe(dimension, similarity);
        var nativeTraining = new NativeTrainingProbe();
        var sampleVectors = models.sample.getBaseRavv();

        var estimates = new ArrayList<Estimate>();
        var seen = new HashSet<List<Object>>();
        for (var build : spec.buildPoints()) {
            var buildModel = build.buildCompressor == null ? null : models.get(build.buildCompressor);
            for (var searchCase : spec.search.cases()) {
                for (var ids : spec.featuresFor(build, searchCase)) {
                    for (var searchParams : searchCase.searchCompressors) {
                        var searchModel = models.get(searchParams);
                        if (!seen.add(List.of(build, ids, label(searchModel)))) continue;

                        String invalid = invalidFusion(ids, buildModel);
                        if (invalid != null) {
                            estimates.add(new Estimate(build, ids, label(buildModel), label(searchModel), null, 0, invalid));
                            continue;
                        }

                        var layers = DiskFootprint.expectedLayers(count, build.layerDegrees(), build.addHierarchy);
                        // fused codes in the graph serve search; any other compressed search needs its own codes
                        boolean fused = ids.contains(FeatureId.FUSED_ASH) || ids.contains(FeatureId.FUSED_PQ);
                        boolean needsCodes = searchModel != null && !fused;

                        long rawVectors = config.useDatasetPrefetching ? 0 : count * models.vectorBytes();
                        long buildCodes = buildModel == null ? 0 : models.codesRam(buildModel, count);
                        long graph = RamFootprint.onHeapGraphBytes(layers, build.neighborOverflow);
                        long searchCodes = needsCodes ? models.codesRam(searchModel, count) : 0;

                        DiskFootprint footprint = null;
                        RamFootprint ram;
                        long codes = 0;
                        if (build.inMemoryIndex()) {
                            // searched where it was built, scoring with the source vectors or the codes
                            ram = new RamFootprint(rawVectors, buildCodes, graph, 0, 0, searchCodes,
                                    graph + count * models.vectorBytes(), 0);
                        } else {
                            var features = features(ids, dimension, build, buildModel, models);
                            int pageBytes = build.pageAlignment == null ? 0 : build.pageAlignment;
                            footprint = DiskFootprint.of(OnDiskGraphIndex.CURRENT_VERSION, features, layers, pageBytes);
                            codes = needsCodes ? models.codesBytes(searchModel, count) : 0;
                            long writerModels = ids.contains(FeatureId.NVQ_VECTORS) ? models.nvq(dimension).ramBytesUsed() : 0;
                            int sourceCode = fused ? buildModel.compressedVectorSize() : 0;
                            ram = new RamFootprint(rawVectors, buildCodes, graph, writerModels,
                                    RamFootprint.onDiskIndexBytes(features, layers, sourceCode), searchCodes, 0,
                                    footprint.totalBytes() + codes);
                        }
                        var trainedModels = new ArrayList<CompressorParameters>();
                        if (build.buildCompressor != null) trainedModels.add(build.buildCompressor.apply(models.sample));
                        trainedModels.add(searchParams.apply(models.sample));
                        // models train one at a time, so the largest one sets the peak
                        long heapTraining = 0, nativeBytes = 0;
                        for (var params : trainedModels) {
                            long heap = training.trainingBytes(params, count);
                            long nat = nativeTraining.nativeTrainingBytes(params, count, dimension, similarity);
                            if (heap + nat > heapTraining + nativeBytes) {
                                heapTraining = heap;
                                nativeBytes = nat;
                            }
                        }
                        ram.trainingBytes = heapTraining;
                        ram.nativeTrainingBytes = nativeBytes;
                        ram.buildThreads = build.workers != null ? build.workers : PhysicalCoreExecutor.getPhysicalCoreCount();
                        ram.buildScratchPerThread = scratch.buildBytesPerThread(build,
                                buildModel == null ? null : models.codes(buildModel), sampleVectors, similarity);
                        ram.searchThreads = searchCase.workerCounts().stream()
                                .mapToInt(w -> w == null ? PhysicalCoreExecutor.getPhysicalCoreCount() : w).max().orElseThrow();
                        ram.searchScratchPerThread = scratch.searchBytesPerThread(build, searchCase, searchModel,
                                searchModel == null ? null : models.codes(searchModel), sampleVectors, similarity);
                        var estimate = new Estimate(build, ids, label(buildModel), label(searchModel), footprint, codes, null);
                        estimate.ram = ram;
                        estimates.add(estimate);
                    }
                }
            }
        }
        return estimates;
    }

    private static Map<FeatureId, Feature> features(Set<FeatureId> ids, int dimension, BuildConfig build,
                                                    VectorCompressor<?> buildModel, Models models) {
        int maxDegree = build.layerDegrees().stream().mapToInt(Integer::intValue).max().orElseThrow();
        var features = new EnumMap<FeatureId, Feature>(FeatureId.class);
        for (var id : ids) {
            switch (id) {
                case INLINE_VECTORS:
                    features.put(id, new InlineVectors(dimension));
                    break;
                case INLINE_BYTE_VECTORS:
                    features.put(id, new InlineByteVectors(dimension));
                    break;
                case NVQ_VECTORS:
                    features.put(id, new NVQ(models.nvq(dimension)));
                    break;
                case FUSED_PQ:
                case FUSED_ASH:
                    // fused codes come from the build compressor, as in FusedPQProvider and FusedASHProvider
                    features.put(id, id == FeatureId.FUSED_PQ
                            ? new FusedPQ(maxDegree, (ProductQuantization) buildModel)
                            : new FusedASH(maxDegree, (AsymmetricHashing) buildModel));
                    break;
                default:
                    throw new IllegalArgumentException("No size estimate for feature " + id);
            }
        }
        return features;
    }

    /**
     * Why BenchYAML would not build this feature set, or null if it would: fused codes come from the build
     * compressor, so fused PQ needs PQ construction with 256 clusters and fused ASH needs ASH construction.
     */
    private static String invalidFusion(Set<FeatureId> ids, VectorCompressor<?> buildModel) {
        if (ids.contains(FeatureId.FUSED_PQ) && !(buildModel instanceof ProductQuantization
                && ((ProductQuantization) buildModel).getClusterCount() == 256)) {
            return "fused PQ requires PQ construction compression with 256 clusters";
        }
        if (ids.contains(FeatureId.FUSED_ASH) && !(buildModel instanceof AsymmetricHashing)) {
            return "fused ASH requires ASH construction compression";
        }
        return null;
    }

    private static String label(VectorCompressor<?> model) {
        return model == null ? "none" : model.toString();
    }

    /** Models trained on the sample, shared by every index that uses the same parameters. */
    private static final class Models {
        final DataSet sample;
        private final Map<VectorCompressor<?>, CompressedVectors> sampleCodes = new HashMap<>();
        private final Map<String, VectorCompressor<?>> compressors = new HashMap<>();
        private final Map<VectorCompressor<?>, long[]> codeSizes = new HashMap<>();
        private final Map<VectorCompressor<?>, long[]> codeRam = new HashMap<>();
        private NVQuantization nvq;

        Models(DataSet sample) {
            this.sample = sample;
        }

        /** The model for these parameters, or null for full precision. */
        VectorCompressor<?> get(Function<DataSet, CompressorParameters> parameters) {
            var params = parameters.apply(sample).forSample();
            if (params == CompressorParameters.NONE) return null;
            String key = params.supportsCaching() ? params.idStringFor(sample) : params.toString();
            return compressors.computeIfAbsent(key, __ -> params.computeCompressor(sample));
        }

        NVQuantization nvq(int dimension) {
            if (nvq == null) nvq = NVQuantization.compute(sample.getBaseRavv(), NVQProvider.subvectors(dimension));
            return nvq;
        }

        /**
         * Bytes {@link CompressedVectors#write} produces for {@code count} vectors. The format is a fixed part (the
         * model) plus one code per vector, so two sample sizes determine it.
         */
        long codesBytes(VectorCompressor<?> model, int count) throws IOException {
            var line = codeSizes.get(model);
            if (line == null) {
                long half = written(model, SAMPLE_SIZE / 2), full = written(model, SAMPLE_SIZE);
                long perVector = (full - half) / (SAMPLE_SIZE - SAMPLE_SIZE / 2);
                line = new long[]{full - perVector * SAMPLE_SIZE, perVector};
                codeSizes.put(model, line);
            }
            return line[0] + line[1] * count;
        }

        /** Heap of {@code count} encoded vectors with their model, from {@code ramBytesUsed()} at two sample sizes. */
        long codesRam(VectorCompressor<?> model, int count) {
            var line = codeRam.computeIfAbsent(model, m -> {
                long half = m.encodeAll(subset(SAMPLE_SIZE / 2)).ramBytesUsed();
                long full = m.encodeAll(subset(SAMPLE_SIZE)).ramBytesUsed();
                long perVector = (full - half) / (SAMPLE_SIZE - SAMPLE_SIZE / 2);
                return new long[]{full - perVector * SAMPLE_SIZE, perVector};
            });
            return line[0] + line[1] * count;
        }

        /** The sample encoded with {@code model}. */
        CompressedVectors codes(VectorCompressor<?> model) {
            return sampleCodes.computeIfAbsent(model, m -> m.encodeAll(sample.getBaseRavv()));
        }

        /** Heap of one source vector as the benchmark holds it: the vector and its list slot. */
        long vectorBytes() {
            return sample.getBaseRavv().getVector(0).ramBytesUsed() + RamUsageEstimator.NUM_BYTES_OBJECT_REF;
        }

        private ListRandomAccessVectorValues subset(int n) {
            var base = sample.getBaseRavv();
            return new ListRandomAccessVectorValues(
                    IntStream.range(0, n).mapToObj(base::getVector).collect(Collectors.toList()), base.dimension());
        }

        private long written(VectorCompressor<?> model, int n) throws IOException {
            var subset = subset(n);
            var file = Files.createTempFile("footprint", ".codes");
            try {
                try (var out = new BufferedRandomAccessWriter(file)) {
                    model.encodeAll(subset).write(out);
                }
                return Files.size(file);
            } finally {
                Files.deleteIfExists(file);
            }
        }
    }

    /** Random vectors of the target dimension: model sizes depend on shape only. */
    private static DataSet sample(int dimension, VectorSimilarityFunction similarity) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(42);
        var vectors = new ArrayList<VectorFloat<?>>(SAMPLE_SIZE);
        for (int i = 0; i < SAMPLE_SIZE; i++) {
            var v = vts.createFloatVector(dimension);
            for (int d = 0; d < dimension; d++) v.set(d, (float) random.nextGaussian());
            vectors.add(v);
        }
        return new SimpleDataSet("footprint-sample", similarity, vectors, List.of(vectors.get(0)), List.of(List.of(0)));
    }

    private static String describe(BuildConfig build) {
        var params = new StringBuilder();
        build.reportedParameters().forEach((k, v) -> {
            if (params.length() > 0) params.append(", ");
            params.append(k).append('=').append(v);
        });
        return params.toString();
    }

    private static String bytes(long n) {
        if (n < 1024) return n + " B";
        String[] units = {"KiB", "MiB", "GiB", "TiB"};
        double v = n;
        int u = -1;
        while (v >= 1024 && u < units.length - 1) {
            v /= 1024;
            u++;
        }
        return String.format("%.2f %s", v, units[u]);
    }
}
