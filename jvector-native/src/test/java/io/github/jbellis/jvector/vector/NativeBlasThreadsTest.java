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
package io.github.jbellis.jvector.vector;

import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.util.LinearAlgebra;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.TimeUnit;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** The native provider sets BLAS threads, and ASH training bounds them by its executor. */
class NativeBlasThreadsTest {
    // A fake process-wide library: one count shared by every thread, like openblas_set_num_threads.
    private static int processCount;
    private static void fakeSet(int threads) { processCount = threads; }
    private static int fakeGet() { return processCount; }

    private static NativeBlasThreads.Control processWide() throws Exception {
        var lookup = java.lang.invoke.MethodHandles.lookup();
        var set = lookup.findStatic(NativeBlasThreadsTest.class, "fakeSet",
                java.lang.invoke.MethodType.methodType(void.class, int.class));
        var get = lookup.findStatic(NativeBlasThreadsTest.class, "fakeGet",
                java.lang.invoke.MethodType.methodType(int.class));
        return new NativeBlasThreads.Control("fake process-wide", set, get, true);
    }

    @Test
    void overlappingProcessWideScopesHoldTheCountUntilTheLastCloses() throws Exception {
        var control = processWide();
        processCount = 48;
        int a = control.set(1);                 // scope A opens on one thread
        int b = control.set(1);                 // scope B opens on another before A closes
        assertEquals(1, processCount);
        control.set(a);                         // A closes while B is still open
        assertEquals(1, processCount, "B must keep its single thread");
        control.set(b);                         // B closes last
        assertEquals(48, processCount, "The process count must be restored");
        control.set(b);                         // a repeated restore changes nothing
        assertEquals(48, processCount);
    }

    @Test
    void aConflictingProcessWideScopeDoesNotChangeTheHeldCount() throws Exception {
        var control = processWide();
        processCount = 48;
        int a = control.set(1);
        int b = control.set(4);                 // cannot change a count another thread is using
        assertEquals(1, processCount);
        control.set(b);
        control.set(a);
        assertEquals(48, processCount);
    }

    private static boolean supported() {
        return !"none".equals(NativeBlasThreads.description());
    }

    @Test
    void setterReturnsTheValueToRestore() {
        assumeTrue(supported(), "No native BLAS thread control on this host");
        int previous = NativeBlasThreads.set(3);
        try {
            assertEquals(3, NativeBlasThreads.set(previous), NativeBlasThreads.description());
        } finally {
            NativeBlasThreads.set(previous);
        }
    }

    @Test
    void openBlasScopesOnTwoThreadsShareAndRestoreTheProcessCount() throws Throwable {
        assumeTrue(NativeBlasThreads.description().startsWith("OpenBLAS"), "OpenBLAS is not the native BLAS");
        assumeTrue(!NativeBlasThreads.description().contains("OpenMP"), "OpenBLAS built with OpenMP sets threads per thread");
        // openblas_set_num_threads_local also sets the process-wide count, so OpenBLAS without
        // OpenMP must use the reference-counted process-wide path.
        assertEquals("OpenBLAS process-wide threads", NativeBlasThreads.description());
        String path = System.getProperty("dev.ludovic.netlib.blas.nativeLibPath");
        String library = path != null ? path : System.getProperty("dev.ludovic.netlib.blas.nativeLib", "libblas.so.3");
        var symbol = java.lang.foreign.SymbolLookup.libraryLookup(library, java.lang.foreign.Arena.global())
                .find("openblas_get_num_threads").orElseThrow();
        var get = java.lang.foreign.Linker.nativeLinker().downcallHandle(symbol,
                java.lang.foreign.FunctionDescriptor.of(java.lang.foreign.ValueLayout.JAVA_INT));
        int original = (int) get.invokeExact();
        assumeTrue(original > 1, "OpenBLAS already uses one thread");

        int a = NativeBlasThreads.set(1);                          // scope A opens on this thread
        int[] b = new int[1];
        runOnAnotherThread(() -> b[0] = NativeBlasThreads.set(4)); // scope B opens on another thread
        assertEquals(1, (int) get.invokeExact(), "B must join A's count, not replace it");
        NativeBlasThreads.set(a);                                  // A closes while B is still open
        assertEquals(1, (int) get.invokeExact(), "B must keep the count while it is open");
        runOnAnotherThread(() -> NativeBlasThreads.set(b[0]));     // B closes last
        assertEquals(original, (int) get.invokeExact(), "The process count must be restored");
    }

    private static void runOnAnotherThread(Runnable task) throws InterruptedException {
        var thread = new Thread(task);
        thread.start();
        thread.join();
    }

    @Test
    void trainingUsesOneBlasThreadWithoutAnExecutorAndTheExecutorSizeWithOne() throws Exception {
        assumeTrue(supported() && Files.isDirectory(Path.of("/proc/self/task")),
                "Needs native BLAS thread control and Linux thread accounting");
        int cores = Runtime.getRuntime().availableProcessors();
        assumeTrue(cores >= 4, "Needs enough CPUs to tell one BLAS thread from many");
        int single = nativeThreadsBusy("single");
        int pooled = nativeThreadsBusy("pooled");
        // The executor's own thread runs one share of the work, so at most cores - 1 native threads join it.
        int many = Math.min(8, cores / 2);
        assertTrue(single <= 1, "Training without an executor ran on " + single + " native threads");
        assertTrue(pooled >= single + many, "Training with a " + cores + "-thread executor ran on only "
                + pooled + " native threads; the BLAS limit may not be applied");
    }

    /** Native-library threads that use CPU while a fresh JVM trains ASH with ITQ. */
    private static int nativeThreadsBusy(String mode) throws Exception {
        var output = Files.createTempFile("blas-threads-", ".log");
        Process child = null;
        try {
            var builder = new ProcessBuilder(Path.of(System.getProperty("java.home"), "bin", "java").toString(),
                    "--add-modules=jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED",
                    "-Djvector.vectorization_provider=native", "-cp", System.getProperty("java.class.path"),
                    TrainingProbe.class.getName(), mode)
                    .redirectErrorStream(true).redirectOutput(output.toFile());
            for (var name : new String[] {"MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS"}) {
                builder.environment().remove(name);
            }
            // MKL otherwise caps its threads at physical cores, below the count JVector sets on SMT hosts.
            builder.environment().put("MKL_DYNAMIC", "FALSE");
            child = builder.start();
            assertTrue(child.waitFor(120, TimeUnit.SECONDS), "Training probe timed out");
            String log = Files.readString(output);
            assertEquals(0, child.exitValue(), log);
            var match = Pattern.compile("native-threads-busy=(\\d+)").matcher(log);
            assertTrue(match.find(), log);
            return Integer.parseInt(match.group(1));
        } finally {
            if (child != null && child.isAlive()) child.destroyForcibly().waitFor();
            Files.deleteIfExists(output);
        }
    }

    public static final class TrainingProbe {
        public static void main(String[] args) throws Exception {
            var values = new Values(12_000, 512);
            // Load the BLAS library first: OpenBLAS starts its whole idle thread pool when it loads,
            // so only the threads that then do work show how many threads training used. Choose the
            // backend first too: its one-time self-check runs on one BLAS thread per physical core
            // whatever training will use, and MKL's OpenMP threads then spin for a while.
            NativeBlasThreads.description();
            LinearAlgebra.getInstance();
            settle();
            var before = nativeCpuTicks();
            if ("pooled".equals(args[0])) {
                var pool = new ForkJoinPool(Runtime.getRuntime().availableProcessors());
                AsymmetricHashing.initialize(values, VectorSimilarityFunction.DOT_PRODUCT, AsymmetricHashing.ITQ, AsymmetricHashing.HEADER_BITS + 512, 1, 2, pool);
                pool.shutdown();
            } else {
                AsymmetricHashing.initialize(values, VectorSimilarityFunction.DOT_PRODUCT, AsymmetricHashing.ITQ, AsymmetricHashing.HEADER_BITS + 512, 1, 2);
            }
            int busy = 0;
            for (var thread : nativeCpuTicks().entrySet()) {
                if (thread.getValue() - before.getOrDefault(thread.getKey(), 0L) >= 2) busy++;
            }
            System.out.println("native-threads-busy=" + busy);
        }

        /** Waits, up to 5 s, until the native threads stop using CPU after the library starts them. */
        private static void settle() throws Exception {
            long previous = -1;
            for (int i = 0; i < 25; i++) {
                long total = nativeCpuTicks().values().stream().mapToLong(Long::longValue).sum();
                if (total == previous) return;
                previous = total;
                Thread.sleep(200);
            }
        }

        /**
         * CPU time, in clock ticks, of each thread the JVM did not name. The JVM names its own and
         * Java threads, so these are the threads native libraries such as MKL's OpenMP runtime or
         * OpenBLAS's pool start; they keep the process name.
         */
        private static Map<String, Long> nativeCpuTicks() throws Exception {
            var ticks = new HashMap<String, Long>();
            try (var tasks = Files.list(Path.of("/proc/self/task"))) {
                for (var task : (Iterable<Path>) tasks::iterator) {
                    try {
                        if (!"java".equals(Files.readString(task.resolve("comm")).trim())) continue;
                        String stat = Files.readString(task.resolve("stat"));
                        // Fields after the name: state is field 3, utime 14 and stime 15.
                        String[] fields = stat.substring(stat.lastIndexOf(')') + 2).split(" ");
                        ticks.put(task.getFileName().toString(), Long.parseLong(fields[11]) + Long.parseLong(fields[12]));
                    } catch (NoSuchFileException exited) {
                        // The thread ended while listing.
                    }
                }
            }
            return ticks;
        }
    }

    private static final class Values implements RandomAccessVectorValues {
        private final VectorFloat<?>[] vectors;

        Values(int count, int dim) {
            var types = VectorizationProvider.getInstance().getVectorTypeSupport();
            var random = new Random(7);
            vectors = new VectorFloat<?>[count];
            for (int i = 0; i < count; i++) {
                float[] value = new float[dim];
                for (int j = 0; j < dim; j++) value[j] = (float) random.nextGaussian();
                vectors[i] = types.createFloatVector(value);
                VectorUtil.l2normalize(vectors[i]);
            }
        }

        public int size() { return vectors.length; }
        public int dimension() { return vectors[0].length(); }
        public VectorFloat<?> getVector(int i) { return vectors[i]; }
        public boolean isValueShared() { return false; }
        public RandomAccessVectorValues copy() { return this; }
    }
}
