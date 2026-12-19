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

package io.github.jbellis.jvector.quantization;

import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.graph.disk.CommonHeader;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineAffineInt8Vectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedNVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedVectors;
import io.github.jbellis.jvector.util.ExplicitThreadLocal;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.util.ThreadScratch;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.io.InputStream;
import java.lang.instrument.Instrumentation;
import java.lang.management.ManagementFactory;
import java.lang.reflect.Field;
import java.lang.reflect.Modifier;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.EnumMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.TimeUnit;
import java.util.function.IntFunction;
import java.util.jar.Attributes;
import java.util.jar.JarEntry;
import java.util.jar.JarOutputStream;
import java.util.jar.Manifest;

import static org.junit.Assert.*;

/** Independent JVM sizing, including actual collection capacities and shared object identities. */
public class TestRetainedMemoryAccounting {
    /** A test-only startup agent: no agent or module-opening options are needed by production. */
    public static class Agent {
        static Instrumentation instrumentation;
        public static void premain(String arguments, Instrumentation value) {
            instrumentation = value;
        }
    }

    @Test
    public void matchesJvmFootprintsAcrossLayouts() throws Exception {
        var directory = Files.createTempDirectory("pq-retained-memory-");
        try {
            var agent = directory.resolve("agent.jar");
            var manifest = new Manifest();
            manifest.getMainAttributes().put(Attributes.Name.MANIFEST_VERSION, "1.0");
            manifest.getMainAttributes().putValue("Premain-Class", Agent.class.getName());
            String resource = Agent.class.getName().replace('.', '/') + ".class";
            try (var out = new JarOutputStream(Files.newOutputStream(agent), manifest);
                 InputStream in = Agent.class.getClassLoader().getResourceAsStream(resource)) {
                assertNotNull(in);
                out.putNextEntry(new JarEntry(resource));
                in.transferTo(out);
                out.closeEntry();
            }
            var layouts = new ArrayList<List<String>>();
            for (int alignment : new int[]{8, 16}) {
                for (String references : List.of("+", "-")) {
                    for (String classPointers : List.of("+", "-")) {
                        // Before JDK-8241825 (JDK 15), disabling compressed oops also
                        // disables compressed class pointers; this combination cannot be tested.
                        if (Runtime.version().feature() < 15 && references.equals("-") && classPointers.equals("+")) continue;
                        layouts.add(List.of("-XX:" + references + "UseCompressedOops",
                                "-XX:" + classPointers + "UseCompressedClassPointers",
                                "-XX:ObjectAlignmentInBytes=" + alignment));
                    }
                    if (Runtime.version().feature() >= 25) {
                        layouts.add(List.of("-XX:+UseCompactObjectHeaders", "-XX:" + references + "UseCompressedOops",
                                "-XX:ObjectAlignmentInBytes=" + alignment));
                    }
                }
            }
            for (int i = 0; i < layouts.size(); i++) {
                var command = new ArrayList<String>();
                command.add(Path.of(System.getProperty("java.home"), "bin", "java").toString());
                command.addAll(List.of("-Xmx2g", "-XX:ActiveProcessorCount=4", "-javaagent:" + agent,
                        "--add-opens=java.base/java.util=ALL-UNNAMED",
                        "--add-opens=java.base/java.lang=ALL-UNNAMED",
                        "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED",
                        "-Djvector.vectorization_provider=" + System.getProperty("jvector.vectorization_provider", "default")));
                if (Runtime.version().feature() >= 20) command.add("--add-modules=jdk.incubator.vector");
                if (Runtime.version().feature() >= 22) {
                    command.add("--enable-native-access=ALL-UNNAMED");
                    command.add("--add-opens=java.base/jdk.internal.foreign=ALL-UNNAMED");
                }
                command.addAll(layouts.get(i));
                command.add("-cp");
                command.add(System.getProperty("java.class.path"));
                command.add(getClass().getName());
                var output = directory.resolve("layout-" + i + ".log");
                Process process = new ProcessBuilder(command).redirectErrorStream(true).redirectOutput(output.toFile()).start();
                try {
                    assertTrue("Memory verification timed out: " + layouts.get(i), process.waitFor(120, TimeUnit.SECONDS));
                    if (process.exitValue() != 0) fail(layouts.get(i) + "\n" + Files.readString(output));
                    try (var lines = Files.lines(output)) {
                        lines.filter(line -> line.startsWith("Footprint ")).forEach(System.out::println);
                    }
                    System.out.println("Verified JVM footprints: JDK " + Runtime.version().feature()
                            + ", " + layouts.get(i));
                } finally {
                    if (process.isAlive()) process.destroyForcibly().waitFor();
                }
            }
        } finally {
            try (var files = Files.walk(directory)) {
                for (Path file : (Iterable<Path>) files.sorted(Collections.reverseOrder())::iterator) Files.delete(file);
            }
        }
    }

    /** Executed in forked VMs, with instrumentation rather than the production sizing utility. */
    public static void main(String[] args) throws Exception {
        assertNotNull("Startup agent was not loaded", Agent.instrumentation);
        verifyRequestedLayout();
        verifyBuffers();
        verifyPQStorage();
        verifyBQStorage();
        verifyAint8Storage();
        verifyGraphs();
        verifyAshGraphs();
        System.out.println("Footprint graph metadata maxError=" + maxMetadataError);
        System.out.println("Footprint ASH native-handle maxError=" + maxNativeHandleError);
        System.out.println("Retained-memory footprints match the JVM");
    }

    private static void verifyRequestedLayout() throws Exception {
        Class<?> beanClass = Class.forName("com.sun.management.HotSpotDiagnosticMXBean");
        Object bean = ManagementFactory.class.getMethod("getPlatformMXBean", Class.class).invoke(null, beanClass);
        for (String argument : ManagementFactory.getRuntimeMXBean().getInputArguments()) {
            if (!argument.startsWith("-XX:")) continue;
            String option = argument.substring(4);
            if (!(option.contains("UseCompressed") || option.contains("UseCompactObjectHeaders")
                    || option.startsWith("ObjectAlignmentInBytes="))) continue;
            String expected;
            String name;
            if (option.charAt(0) == '+' || option.charAt(0) == '-') {
                name = option.substring(1);
                expected = Boolean.toString(option.charAt(0) == '+');
            } else {
                int equals = option.indexOf('=');
                name = option.substring(0, equals);
                expected = option.substring(equals + 1);
            }
            Object value = beanClass.getMethod("getVMOption", String.class).invoke(bean, name);
            assertEquals("Requested layout was not enabled: " + argument, expected,
                    value.getClass().getMethod("getValue").invoke(value));
        }
    }

    private static void verifyBuffers() throws Exception {
        for (String implementation : List.of("ArrayByteSequence", "MemorySegmentByteSequence")) {
            final Class<?> type;
            try {
                type = Class.forName("io.github.jbellis.jvector.vector." + implementation);
            } catch (ClassNotFoundException e) {
                // Native module is not on the scalar/Panama-only reactor classpath.
                continue;
            }
            var constructor = type.getDeclaredConstructor(int.class);
            constructor.setAccessible(true);
            for (int size : new int[]{0, 1, 4, 7, 8, 15, 16, 17, 31, 32, 33, 48, 96, 192, 384, 768}) {
                var code = (ByteSequence<?>) constructor.newInstance(size);
                assertEquals(implementation + " size=" + size, measured(code, Collections.emptySet()), code.ramBytesUsed());
                var source = new FusedPQ.FusedPQInlineSource(code);
                long measuredSource = measured(source, Collections.emptySet());
                assertEquals(measuredSource, source.ramBytesUsed());
                if (size == 384) System.out.println("Footprint " + implementation
                        + " source384 reported=" + source.ramBytesUsed() + " measured=" + measuredSource);
                if (size >= 4) {
                    var slice = code.slice(1, size - 2);
                    assertEquals("Slice must retain its full backing storage", measured(slice, Collections.emptySet()), slice.ramBytesUsed());
                    var nested = slice.slice(1, 0);
                    assertEquals(measured(nested, Collections.emptySet()), nested.ramBytesUsed());
                }
            }
        }
    }

    private static void verifyGraphs() throws Exception {
        var types = VectorizationProvider.getInstance().getVectorTypeSupport();
        int[][] shapes = {{0, 0, 1}, {1, 0, 1}, {7, 2, 1}, {37, 8, 1}, {257, 32, 1},
                {37, 8, 2}, {257, 32, 4}, {65, 2, 12}, {37, 2, 32}};
        for (int version = 2; version <= OnDiskGraphIndex.CURRENT_VERSION; version++) {
            for (int[] shape : shapes) {
                if (version < 4 && shape[2] > 1) continue;
                verifyGraph(version, shape, null);
                if (version < 6 || shape[0] == 0) continue;
                for (int codeSize : new int[]{1, 7, 17, 48, 96, 192, 384, 768}) {
                    var books = new VectorFloat<?>[codeSize];
                    var subspaces = new int[codeSize][2];
                    for (int j = 0; j < codeSize; j++) {
                        books[j] = types.createFloatVector(256);
                        subspaces[j] = new int[]{1, j};
                    }
                    var pq = new ProductQuantization(books, 256, subspaces, null, KMeansPlusPlusClusterer.UNWEIGHTED);
                    verifyGraph(version, shape, pq);
                    if (codeSize == 48) {
                        for (FeatureId feature : List.of(FeatureId.NVQ_VECTORS, FeatureId.SEPARATED_VECTORS, FeatureId.SEPARATED_NVQ)) {
                            verifyGraph(version, shape, pq, feature);
                        }
                        if (version >= 7) verifyGraph(version, shape, pq, FeatureId.INLINE_AINT8_VECTORS);
                    }
                }
            }
        }
    }

    /** Fused ASH graphs, also page-aligned; measured again after a search creates the model's query caches. */
    private static void verifyAshGraphs() throws Exception {
        var types = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(4127);
        var input = new VectorFloat<?>[97];
        for (int i = 0; i < input.length; i++) {
            input[i] = types.createFloatVector(64);
            for (int d = 0; d < 64; d++) input[i].set(d, random.nextFloat() - .5f);
            io.github.jbellis.jvector.vector.VectorUtil.l2normalize(input[i]);
        }
        var values = io.github.jbellis.jvector.graph.MockVectorValues.fromValues(input);
        var dot = io.github.jbellis.jvector.vector.VectorSimilarityFunction.DOT_PRODUCT;
        for (int bits : new int[]{1, 2, 4}) {
            var ash = AsymmetricHashing.initialize(values, dot, AsymmetricHashing.RANDOM,
                    AsymmetricHashing.HEADER_BITS + 33 * bits, 1, bits);
            var encoded = ash.encodeAll(values, java.util.concurrent.ForkJoinPool.commonPool());
            assertModelHeap("ASH bits=" + bits, ash);
            for (int levels : new int[]{1, 3}) {
                for (boolean aligned : new boolean[]{false, true}) {
                    var layers = new ArrayList<CommonHeader.LayerInfo>();
                    for (int level = 0; level < levels; level++) {
                        int count = Math.max(1, input.length >>> level);
                        layers.add(new CommonHeader.LayerInfo(count, Math.min(8, count - 1)));
                    }
                    var graph = new TestUtil.RandomlyConnectedGraphIndex(layers, new Random(7381))
                            .withSimilarity(dot);
                    var path = Files.createTempFile("ash-owned-graph-", ".index");
                    String description = "FusedASH bits=" + bits + " levels=" + levels + " aligned=" + aligned;
                    try {
                        var suppliers = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
                        try (var view = graph.getView()) {
                            var builder = new OnDiskGraphIndexWriter.Builder(graph, path)
                                    .with(new FusedASH(8, ash)).with(new InlineVectors(64));
                            if (aligned) builder.withPageAlignment(4096);
                            suppliers.put(FeatureId.FUSED_ASH, node -> new FusedASH.State(view, encoded, node));
                            suppliers.put(FeatureId.INLINE_VECTORS, node -> new InlineVectors.State(input[node]));
                            try (var writer = builder.build()) { writer.write(suppliers); }
                        }
                        try (var reader = new SimpleMappedReader.Supplier(path);
                             var loaded = OnDiskGraphIndex.load(reader, 0)) {
                            Set<Object> external = Collections.newSetFromMap(new IdentityHashMap<>());
                            external.add(reader);
                            var format = OnDiskGraphIndex.class.getDeclaredField("format");
                            format.setAccessible(true);
                            external.add(format.get(loaded));
                            assertGraphEquals(description, loaded, external);
                            try (var searcher = new io.github.jbellis.jvector.graph.GraphSearcher(loaded)) {
                                var view = (OnDiskGraphIndex.View) searcher.getView();
                                var fused = view.approximateScoreFunctionFor(input[3], dot);
                                var scores = new io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider(
                                        fused, view.rerankerFor(input[3], dot), dot);
                                searcher.search(scores, 10, 10, 0f, 0f, io.github.jbellis.jvector.util.Bits.ALL);
                            }
                            assertGraphEquals(description + " searched", loaded, external);
                            for (var feature : loaded.getFeatures().values()) {
                                if (feature instanceof FusedASH) {
                                    var model = FusedASH.class.getDeclaredField("ash");
                                    model.setAccessible(true);
                                    assertModelHeap(description + " searched model", (AsymmetricHashing) model.get(feature));
                                }
                            }
                        }
                    } finally {
                        Files.deleteIfExists(path);
                    }
                }
            }
        }
    }

    /**
     * The heap held by native segment handles is estimated: the arena bookkeeping behind each segment's scope is
     * not reachable through the public API (roughly 60 bytes per segment). A model holds a few native segments,
     * more once queries have created their projections; this does not grow with the data.
     */
    private static final long NATIVE_HANDLE_TOLERANCE = 512;
    private static long maxNativeHandleError;

    private static void assertModelHeap(String message, AsymmetricHashing ash) throws Exception {
        long error = (ash.ramBytesUsed() - ash.nativeBytesUsed()) - measured(ash, Collections.emptySet());
        if (Math.abs(error) > NATIVE_HANDLE_TOLERANCE) fail(message + ": ASH model heap error " + error);
        maxNativeHandleError = Math.max(maxNativeHandleError, Math.abs(error));
    }

    private static void verifyPQStorage() throws Exception {
        var types = VectorizationProvider.getInstance().getVectorTypeSupport();
        for (int codeSize : new int[]{1, 7, 17, 48, 96, 192, 384, 768}) {
            var books = new VectorFloat<?>[codeSize];
            var subspaces = new int[codeSize][2];
            for (int j = 0; j < codeSize; j++) {
                books[j] = types.createFloatVector(256);
                subspaces[j] = new int[]{1, j};
            }
            var pq = new ProductQuantization(books, 256, subspaces, null, KMeansPlusPlusClusterer.UNWEIGHTED);
            var mutable = new MutablePQVectors(pq);
            MutableCompressedVectors<VectorFloat<?>> vectors = mutable;
            assertPQStorage(mutable, pq);
            long emptyBytes = vectors.ramBytesUsed();
            assertThrows(IllegalArgumentException.class, () -> vectors.setZero(-1));
            assertThrows(IllegalArgumentException.class, () -> vectors.setZero(Integer.MAX_VALUE));
            assertEquals(emptyBytes, vectors.ramBytesUsed());
            long singleChunkGrowth = 0;
            for (int ordinal : new int[]{0, 1023, 1024, 1023, 10240, 20480}) {
                long before = vectors.ramBytesUsed();
                long growth = (ordinal == 1024 || ordinal == 20480)
                        ? vectors.encodeAndSet(ordinal, types.createFloatVector(codeSize))
                        : vectors.setZero(ordinal);
                assertEquals("PQ growth at ordinal " + ordinal, vectors.ramBytesUsed() - before, growth);
                if (ordinal == 0) {
                    assertTrue(growth > 0);
                    singleChunkGrowth = growth;
                } else if (ordinal == 1023) {
                    assertEquals(0, growth);
                } else if (ordinal == 1024) {
                    assertEquals(singleChunkGrowth, growth);
                } else {
                    // Sparse writes past initial backing array allocate intervening chunks and expand the array.
                    assertTrue(growth > singleChunkGrowth);
                }
                assertPQStorage(mutable, pq);
            }
            long bytes = vectors.ramBytesUsed();
            assertEquals(0, vectors.setZero(0)); // Logical deletion/reuse does not free or allocate chunk capacity.
            assertEquals(0, vectors.encodeAndSet(7, types.createFloatVector(codeSize)));
            assertEquals(0, vectors.encodeAndSet(5 * 1024, types.createFloatVector(codeSize)));
            assertEquals(bytes, vectors.ramBytesUsed());
            assertPQStorage(mutable, pq);

            var full = types.createByteSequence(codeSize * 3);
            ByteSequence<?>[] chunks = {full.slice(0, codeSize), full.slice(codeSize, codeSize), full.slice(0, codeSize)};
            var immutable = new ImmutablePQVectors(pq, chunks, 3, 1);
            assertPQStorage(immutable, pq);
            chunks[0] = null; // Caller cannot replace the immutable instance's owned reference array.
            assertNotNull(immutable.get(0));
            assertPQStorage(immutable, pq);
            assertPQStorage(new ImmutablePQVectors(pq, new ByteSequence<?>[0], 0, 1), pq);

            // Lazy caches: a scoring table per similarity function, the cosine magnitude table and,
            // on the native provider, each vector's segment view. Each is counted once created.
            // Scored vectors use whole chunks, as loading and encoding create them.
            var scored = new ImmutablePQVectors(pq, new ByteSequence<?>[]{types.createByteSequence(codeSize * 3)}, 3, 3);
            var query = types.createFloatVector(codeSize);
            for (var vsf : io.github.jbellis.jvector.vector.VectorSimilarityFunction.values()) {
                scored.diversityFunctionFor(0, vsf);
                scored.scoreFunctionFor(query, vsf);
                mutable.diversityFunctionFor(0, vsf);
                assertPQStorage(scored, pq);
                assertPQStorage(mutable, pq);
            }
        }
        var centroid = types.createFloatVector(4);
        var centered = new ProductQuantization(new VectorFloat<?>[]{types.createFloatVector(256 * 4)},
                256, new int[][]{{4, 0}}, centroid, KMeansPlusPlusClusterer.UNWEIGHTED);
        assertPQStorage(new MutablePQVectors(centered), centered);
        var pq = new ProductQuantization(new VectorFloat<?>[]{types.createFloatVector(256)},
                256, new int[][]{{1, 0}}, null, KMeansPlusPlusClusterer.UNWEIGHTED);
        var mutable = new MutablePQVectors(pq);
        MutableCompressedVectors<VectorFloat<?>> concurrentVectors = mutable;
        long beforeConcurrent = concurrentVectors.ramBytesUsed();
        var workers = java.util.concurrent.Executors.newFixedThreadPool(4);
        long reportedGrowth = 0;
        try {
            var futures = new ArrayList<java.util.concurrent.Future<Long>>();
            for (int ordinal : new int[]{0, 15360, 9216, 3072, 15361, 9217, 3073, 1}) {
                futures.add(workers.submit(() -> ordinal % 2 == 0
                        ? concurrentVectors.setZero(ordinal)
                        : concurrentVectors.encodeAndSet(ordinal, types.createFloatVector(1))));
            }
            for (var future : futures) reportedGrowth += future.get();
        } finally {
            workers.shutdownNow();
        }
        assertTrue(reportedGrowth > 0);
        assertEquals(concurrentVectors.ramBytesUsed() - beforeConcurrent, reportedGrowth);
        assertPQStorage(mutable, pq);
    }

    /** MutableBQVectors storage: sparse writes independent of slot zero, overwrites and backing-array growth. */
    private static void verifyBQStorage() throws Exception {
        var types = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(4127);
        for (int dimension : new int[]{1, 64, 65, 128, 384}) {
            var bq = new BinaryQuantization(dimension);
            var mutable = new MutableBQVectors(bq);
            MutableCompressedVectors<VectorFloat<?>> vectors = mutable;
            assertEquals("BQ empty " + dimension, measured(mutable, Collections.emptySet()), vectors.ramBytesUsed());
            long emptyBytes = vectors.ramBytesUsed();
            var v = types.createFloatVector(dimension);
            for (int d = 0; d < dimension; d++) v.set(d, (float) random.nextGaussian());
            assertThrows(IllegalArgumentException.class, () -> vectors.encodeAndSet(-1, v));
            assertThrows(IllegalArgumentException.class, () -> vectors.setZero(Integer.MAX_VALUE));
            assertEquals(emptyBytes, vectors.ramBytesUsed());

            // Nonzero ordinal first (slot zero remains null), then hole, overwrite, slot zero, and array growth.
            long before = vectors.ramBytesUsed();
            long firstGrowth = vectors.encodeAndSet(500, v);
            assertTrue(firstGrowth > 0);
            assertEquals(vectors.ramBytesUsed() - before, firstGrowth);
            assertEquals("BQ sparse " + dimension, measured(mutable, Collections.emptySet()), vectors.ramBytesUsed());

            before = vectors.ramBytesUsed();
            long holeGrowth = vectors.setZero(100);
            assertEquals(firstGrowth, holeGrowth);
            assertEquals(vectors.ramBytesUsed() - before, holeGrowth);
            assertEquals("BQ hole " + dimension, measured(mutable, Collections.emptySet()), vectors.ramBytesUsed());

            before = vectors.ramBytesUsed();
            assertEquals(0, vectors.setZero(500));
            assertEquals(0, vectors.encodeAndSet(100, v));
            assertEquals(before, vectors.ramBytesUsed());
            assertEquals("BQ overwrite " + dimension, measured(mutable, Collections.emptySet()), vectors.ramBytesUsed());

            before = vectors.ramBytesUsed();
            long zeroSlotGrowth = vectors.encodeAndSet(0, v);
            assertEquals(firstGrowth, zeroSlotGrowth);
            assertEquals(vectors.ramBytesUsed() - before, zeroSlotGrowth);
            assertEquals("BQ slot zero " + dimension, measured(mutable, Collections.emptySet()), vectors.ramBytesUsed());

            for (int ordinal : new int[]{1024, 3000}) {
                before = vectors.ramBytesUsed();
                long growth = ordinal == 1024 ? vectors.encodeAndSet(ordinal, v) : vectors.setZero(ordinal);
                assertTrue(growth > firstGrowth);
                assertEquals(vectors.ramBytesUsed() - before, growth);
                assertEquals("BQ expanded " + dimension + " at " + ordinal,
                        measured(mutable, Collections.emptySet()), vectors.ramBytesUsed());
            }
        }
    }

    /** AINT8 quantization and growing rows: empty, then across chunk boundaries with zero rows and gaps. */
    private static void verifyAint8Storage() throws Exception {
        var types = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(4127);
        for (int dimension : new int[]{1, 7, 32, 384, 768}) {
            for (var vsf : VectorSimilarityFunction.values()) {
                var mean = types.createFloatVector(dimension);
                for (int d = 0; d < dimension; d++) mean.set(d, (float) random.nextGaussian());
                var quantization = new AffineInt8Quantization(dimension, vsf, mean);
                assertEquals("AINT8 model " + dimension + " " + vsf, measured(quantization, Collections.emptySet()),
                        quantization.ramBytesUsed());
                var rows = new AffineInt8Vectors(quantization);
                MutableCompressedVectors<VectorFloat<?>> vectors = rows;
                assertEquals("AINT8 rows empty " + dimension, measured(rows, Collections.emptySet()), vectors.ramBytesUsed());
                var v = types.createFloatVector(dimension);
                for (int d = 0; d < dimension; d++) v.set(d, (float) random.nextGaussian());
                var encoded = quantization.encode(v);
                long singleChunkGrowth = 0;
                for (int ordinal : new int[]{0, 1, 1023, 1024, 1500, 3000, 20000, 10000, 0}) {
                    long before = vectors.ramBytesUsed();
                    if (ordinal == 1) {
                        long growth = rows.set(ordinal, encoded);
                        assertEquals(vectors.ramBytesUsed() - before, growth);
                        assertEquals(0, growth);
                    } else {
                        long growth = (ordinal == 1500 || ordinal == 20000)
                                ? vectors.setZero(ordinal)
                                : vectors.encodeAndSet(ordinal, v);
                        assertEquals("AINT8 growth " + dimension + " at " + ordinal,
                                vectors.ramBytesUsed() - before, growth);
                        if (ordinal == 0 && singleChunkGrowth == 0) {
                            assertTrue(growth > 0);
                            singleChunkGrowth = growth;
                        } else if (ordinal == 1024 || ordinal == 3000) {
                            assertEquals(singleChunkGrowth, growth);
                        } else if (ordinal == 20000) {
                            assertTrue(growth > 17L * singleChunkGrowth);
                        } else {
                            assertEquals(0, growth);
                        }
                    }
                    assertEquals("AINT8 rows " + dimension + " up to " + ordinal,
                            measured(rows, Collections.emptySet()), vectors.ramBytesUsed());
                }
            }
        }
    }

    private static void assertPQStorage(PQVectors vectors, ProductQuantization pq) throws Exception {
        Set<Object> external = Collections.newSetFromMap(new IdentityHashMap<>());
        // Each chunk is charged for everything it retains, including backing storage that it may
        // share with other chunks; the chunks are measured one at a time.
        long chunks = 0;
        for (var chunk : vectors.compressedDataChunks) {
            if (chunk == null) continue;
            external.add(chunk);
            chunks += measured(chunk, Collections.emptySet());
        }
        assertEquals("PQ storage, scoring tables and model", measured(vectors, external) + chunks, vectors.ramBytesUsed());
        assertEquals("PQ model", measured(pq, Collections.emptySet()), pq.ramBytesUsed());
    }

    private static void verifyGraph(int version, int[] shape, ProductQuantization pq) throws Exception {
        verifyGraph(version, shape, pq, FeatureId.INLINE_VECTORS);
    }

    private static void verifyGraph(int version, int[] shape, ProductQuantization pq, FeatureId reranking) throws Exception {
        int dimension = pq == null ? 8 : pq.compressedVectorSize();
        var layers = new ArrayList<CommonHeader.LayerInfo>();
        for (int level = 0; level < shape[2]; level++) {
            int count = Math.max(1, shape[0] >>> Math.min(level, 30));
            layers.add(new CommonHeader.LayerInfo(count, Math.min(shape[1], count - 1)));
        }
        ImmutableGraphIndex graph = shape[0] == 0 ? new TestUtil.EmptyGraphIndex(dimension, new Random(7381))
                : new TestUtil.RandomlyConnectedGraphIndex(layers, new Random(7381));
        var types = VectorizationProvider.getInstance().getVectorTypeSupport();
        var vector = types.createFloatVector(dimension);
        var path = Files.createTempFile("pq-owned-graph-", ".index");
        String description = "v" + version + " " + Arrays.toString(shape) + " code=" + dimension + " " + reranking;
        try {
            var suppliers = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
            try (var view = graph.getView()) {
                var builder = new OnDiskGraphIndexWriter.Builder(graph, path).withVersion(version);
                switch (reranking) {
                    case INLINE_VECTORS:
                        builder.with(new InlineVectors(dimension));
                        suppliers.put(reranking, node -> new InlineVectors.State(vector));
                        break;
                    case SEPARATED_VECTORS:
                        builder.with(new SeparatedVectors(dimension, 0));
                        suppliers.put(reranking, node -> new InlineVectors.State(vector));
                        break;
                    case NVQ_VECTORS:
                    case SEPARATED_NVQ:
                        var nvq = NVQuantization.create(types.createFloatVector(dimension), 2);
                        if (reranking == FeatureId.NVQ_VECTORS) builder.with(new NVQ(nvq));
                        else builder.with(new SeparatedNVQ(nvq, 0));
                        var encoded = nvq.encode(vector);
                        suppliers.put(reranking, node -> new NVQ.State(encoded));
                        break;
                    case INLINE_AINT8_VECTORS:
                        var aint8 = new AffineInt8Quantization(dimension, VectorSimilarityFunction.EUCLIDEAN,
                                types.createFloatVector(dimension));
                        builder.with(new InlineAffineInt8Vectors(aint8));
                        var row = aint8.encode(vector);
                        suppliers.put(reranking, node -> new InlineAffineInt8Vectors.State(row));
                        break;
                    default:
                        throw new AssertionError(reranking);
                }
                if (pq != null) {
                    var code = types.createByteSequence(pq.compressedVectorSize());
                    builder.with(new FusedPQ(shape[1], pq));
                    suppliers.put(FeatureId.FUSED_PQ, node -> new FusedPQ.State(view, ignored -> code, node));
                }
                try (var writer = builder.build()) { writer.write(suppliers); }
            }
            try (var reader = new SimpleMappedReader.Supplier(path);
                 var loaded = OnDiskGraphIndex.load(reader, 0);
                 var view = loaded.getView()) {
                Set<Object> external = Collections.newSetFromMap(new IdentityHashMap<>());
                external.add(reader);
                var format = OnDiskGraphIndex.class.getDeclaredField("format");
                format.setAccessible(true);
                external.add(format.get(loaded));
                assertGraphEquals(description, loaded, external);
                // Exposed retained views are prepared during loading. Reads must leave the
                // immutable index's footprint unchanged, including upper-layer node iteration.
                loaded.getFeatureSet().iterator().hasNext();
                loaded.getFeatures().values(); loaded.getFeatures().entrySet();
                for (int level = 1; level < shape[2]; level++) loaded.getNodes(level);
                assertThrows(UnsupportedOperationException.class, () -> loaded.getFeatures().clear());
                assertThrows(UnsupportedOperationException.class, () -> loaded.getFeatureSet().clear());
                if (pq != null) {
                    var sources = view.getInlineSourceFeatures();
                    sources.keySet(); sources.values(); sources.entrySet();
                    assertGraphEquals(description + " views", loaded, external);
                }
                assertGraphEquals(description + " stable", loaded, external);
            }
        } finally {
            Files.deleteIfExists(path);
        }
    }

    /**
     * Fixed per-index metadata (the header's feature map and layer list) is estimated from how the
     * loaders build it. It does not grow with the index; cached adjacency and sources do, so an
     * error in them exceeds this bound in the larger shapes.
     */
    private static final long METADATA_TOLERANCE = 256;
    private static long maxMetadataError;

    private static void assertGraphEquals(String message, OnDiskGraphIndex graph, Set<Object> external) throws Exception {
        long measured = measured(graph, external);
        // Native model memory is part of the reported total but not of the Java heap.
        long expected = measured + graph.nativeBytesUsed();
        long error = graph.ramBytesUsed() - expected;
        long tolerance = METADATA_TOLERANCE + (graph.nativeBytesUsed() > 0 ? NATIVE_HANDLE_TOLERANCE : 0);
        if (Math.abs(error) > tolerance) {
            fail(message + ": reported " + graph.ramBytesUsed() + ", measured " + expected + " (error " + error + ")");
        }
        maxMetadataError = Math.max(maxMetadataError, Math.abs(error));
        assertEquals("Accounting must not allocate retained graph storage", measured, measured(graph, external));
    }

    private static boolean isOwned(Object value) {
        // Models are measured; per-thread scratch and JVM-global objects (such as the vectorization provider,
        // which a projection can capture) are not owned.
        if (value instanceof Class<?> || value instanceof Enum<?>
                || value instanceof ThreadLocal<?> || value instanceof ExplicitThreadLocal<?>
                || value instanceof ThreadScratch<?>
                || value instanceof io.github.jbellis.jvector.vector.VectorUtilSupport) return false;
        if (value.getClass().isArray() && value.getClass().getComponentType().isEnum()) return false;
        if (value instanceof Integer && value == Integer.valueOf((Integer) value)) return false;
        return true;
    }

    private static final ClassValue<Set<Object>> STATIC_REFERENCES = new ClassValue<>() {
        @Override
        protected Set<Object> computeValue(Class<?> type) {
            Set<Object> result = Collections.newSetFromMap(new IdentityHashMap<>());
            for (Class<?> current = type; current != null; current = current.getSuperclass()) {
                for (Class<?> outer = current; outer != null; outer = outer.getDeclaringClass()) {
                    for (Field field : outer.getDeclaredFields()) {
                        if (!Modifier.isStatic(field.getModifiers()) || !Modifier.isFinal(field.getModifiers())
                                || field.getType().isPrimitive()) continue;
                        try {
                            field.setAccessible(true);
                            Object value = field.get(null);
                            if (value != null) result.add(value);
                        } catch (ReflectiveOperationException e) {
                            throw new AssertionError(e);
                        }
                    }
                }
            }
            return result;
        }
    };

    /** Separate reflective traversal: no production sizing, field offsets, or accounting methods. */
    private static long measured(Object root, Set<Object> external) throws Exception {
        Set<Object> visited = Collections.newSetFromMap(new IdentityHashMap<>());
        var pending = new ArrayDeque<Object>();
        pending.add(root);
        long bytes = 0;
        while (!pending.isEmpty()) {
            Object value = pending.removeFirst();
            if (!visited.add(value) || external.contains(value) || !isOwned(value)) continue;
            if (!value.getClass().isArray() && STATIC_REFERENCES.get(value.getClass()).contains(value)) continue;
            bytes += Agent.instrumentation.getObjectSize(value);
            if (value instanceof Object[]) {
                for (Object element : (Object[]) value) if (element != null) pending.add(element);
            } else if (!value.getClass().isArray()) {
                for (Class<?> type = value.getClass(); type != null; type = type.getSuperclass()) {
                    for (Field field : type.getDeclaredFields()) {
                        if (Modifier.isStatic(field.getModifiers()) || field.getType().isPrimitive()) continue;
                        field.setAccessible(true);
                        Object child = field.get(value);
                        if (child != null && !STATIC_REFERENCES.get(field.getDeclaringClass()).contains(child)) pending.add(child);
                    }
                }
            }
        }
        return bytes;
    }
}
