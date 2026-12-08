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

import dev.ludovic.netlib.blas.BLAS;
import dev.ludovic.netlib.lapack.LAPACK;
import io.github.jbellis.jvector.example.benchmarks.datasets.SimpleDataSet;
import io.github.jbellis.jvector.example.util.CompressorParameters;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import javax.management.ObjectName;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.TimeUnit;
import java.util.regex.Pattern;

/**
 * Measures the native memory ASH training uses outside the Java heap.
 *
 * <p>ASH trains with BLAS and LAPACK through netlib, which uses a native library (OpenBLAS, MKL) when one is
 * installed and pure Java otherwise; with JVector's native provider, its models also prepare native projections.
 * Without either, training uses no native memory, so nothing is measured. With a native
 * library, training runs in a child JVM whose heap is fixed and touched up front ({@code -Xms} equal to
 * {@code -Xmx}, {@code -XX:+AlwaysPreTouch}), so heap growth cannot change its resident set. The resident set
 * still grows by the JVM's own native memory (compiled code, compiler arenas, class metadata, thread stacks),
 * which Native Memory Tracking accounts for, while a library's own allocations are invisible to it. The child
 * therefore reports the growth of its peak memory, as the kernel tracks it, minus the growth of the JVM's
 * tracked memory except NMT's "Other", which holds memory allocated through FFM and Unsafe. What remains is
 * the library itself, its per-thread buffers, and native segments, plus the JVM's transient arenas that NMT
 * cannot attribute to the run: the result is high by 20-70 MB, depending on the machine.</p>
 *
 * <p>PQ, NVQ and BQ train in Java and use no native libraries. Native memory does not grow with the training
 * sample (the LAPACK workspace is a Java array), so training is measured at up to {@value #SAMPLE} vectors.</p>
 */
final class NativeTrainingProbe {
    private static final int SAMPLE = 4096;
    private static final String RESULT = "NATIVE_TRAINING_BYTES ";
    private static final Pattern NMT_CATEGORY = Pattern.compile("^-\\s+(.+?) \\(reserved=\\d+, committed=(\\d+)");

    private final Map<String, Long> results = new HashMap<>();

    /** The BLAS and LAPACK implementations netlib loaded, as their class names. */
    static String implementations() {
        return BLAS.getInstance().getClass().getSimpleName() + "/" + LAPACK.getInstance().getClass().getSimpleName();
    }

    /**
     * Whether training uses a native library: netlib's (OpenBLAS, MKL), or JVector's native provider, whose ASH
     * models prepare native projections. When neither runs, training uses no native memory.
     */
    static boolean usesNativeLibrary() {
        return BLAS.getInstance().getClass().getSimpleName().startsWith("JNI")
                || LAPACK.getInstance().getClass().getSimpleName().startsWith("JNI")
                || VectorizationProvider.getInstance().getClass().getSimpleName().equals("NativeVectorizationProvider");
    }

    /** Whether this system's peak memory can be read: on Linux ({@code /proc}) and macOS ({@code footprint}). */
    static boolean canMeasure() {
        return Files.exists(Path.of("/proc/self/status")) || System.getProperty("os.name", "").startsWith("Mac");
    }

    /**
     * Native memory of training {@code params} for vectors of {@code dimension}; 0 for models without any, and on
     * systems where it cannot be measured (see {@link #canMeasure}).
     */
    long nativeTrainingBytes(CompressorParameters params, int count, int dimension, VectorSimilarityFunction similarity) {
        if (!(params instanceof CompressorParameters.ASHParameters) || !usesNativeLibrary() || !canMeasure()) return 0;
        var ash = (CompressorParameters.ASHParameters) params;
        int n = Math.min(SAMPLE, params.trainingVectorCount(count, dimension));
        var args = List.of(String.valueOf(dimension), similarity.name(), String.valueOf(n),
                String.valueOf(ash.optimizer()), String.valueOf(ash.encodedBits()),
                String.valueOf(ash.landmarkCount()), String.valueOf(ash.bitsPerDimension()));
        return results.computeIfAbsent(String.join(" ", args), __ -> runChild(args, (long) n * dimension * Float.BYTES));
    }

    /** As {@link #nativeTrainingBytes}, measured even when netlib runs pure Java, to check the measurement. */
    static long measure(CompressorParameters.ASHParameters ash, int n, int dimension, VectorSimilarityFunction similarity) {
        return runChild(List.of(String.valueOf(dimension), similarity.name(), String.valueOf(n),
                String.valueOf(ash.optimizer()), String.valueOf(ash.encodedBits()),
                String.valueOf(ash.landmarkCount()), String.valueOf(ash.bitsPerDimension())),
                (long) n * dimension * Float.BYTES);
    }

    private static long runChild(List<String> args, long vectorBytes) {
        // room for the vectors, their training copies and the model
        long heapMb = Math.max(512, 8 * vectorBytes / (1 << 20) + 256);
        var command = new ArrayList<String>();
        command.add(ProcessHandle.current().info().command().orElse("java"));
        command.add("-Xms" + heapMb + "m");
        command.add("-Xmx" + heapMb + "m");
        command.add("-XX:+AlwaysPreTouch");
        command.add("-XX:NativeMemoryTracking=summary");
        command.add("--add-modules");
        command.add("jdk.incubator.vector");
        command.add("--enable-native-access=ALL-UNNAMED");
        command.add("-cp");
        command.add(System.getProperty("java.class.path"));
        command.add(NativeTrainingProbe.class.getName());
        command.addAll(args);
        try {
            var process = new ProcessBuilder(command).redirectErrorStream(true).start();
            var output = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            if (!process.waitFor(30, TimeUnit.MINUTES) || process.exitValue() != 0) {
                throw new IllegalStateException("Native training probe failed:\n" + output);
            }
            for (var line : output.split("\n")) {
                if (line.startsWith(RESULT)) return Long.parseLong(line.substring(RESULT.length()).trim());
            }
            throw new IllegalStateException("Native training probe printed no result:\n" + output);
        } catch (IOException e) {
            throw new RuntimeException(e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException(e);
        }
    }

    /** Child JVM: trains once on random vectors and prints the peak memory growth the JVM does not track. */
    public static void main(String[] args) throws Exception {
        int dimension = Integer.parseInt(args[0]);
        var similarity = VectorSimilarityFunction.valueOf(args[1]);
        int n = Integer.parseInt(args[2]);
        var params = new CompressorParameters.ASHParameters(Integer.parseInt(args[3]), Integer.parseInt(args[4]),
                Integer.parseInt(args[5]), Integer.parseInt(args[6]));

        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(19);
        var vectors = new ArrayList<VectorFloat<?>>(n);
        for (int i = 0; i < n; i++) {
            var v = vts.createFloatVector(dimension);
            for (int d = 0; d < dimension; d++) v.set(d, (float) random.nextGaussian());
            vectors.add(v);
        }
        var data = new SimpleDataSet("native-training-probe", similarity, vectors, List.of(vectors.get(0)), List.of(List.of(0)));

        System.gc();
        long footprintBefore = memory(false);
        long trackedBefore = jvmTrackedBytes();
        var model = params.computeCompressor(data);
        long footprintPeak = memory(true);
        // GC structures and compiler arenas also peak tens of megabytes above where they end, but NMT's peaks
        // cover the JVM's whole life, not this run, so only the growth to the end is subtracted. The result is
        // therefore high by up to those transient peaks: 10-68 MB with pure-Java BLAS, which uses none.
        long trackedGrowth = jvmTrackedBytes() - trackedBefore;
        if (model == null) throw new IllegalStateException();
        System.out.println(RESULT + Math.max(0, footprintPeak - footprintBefore - trackedGrowth));
    }

    /**
     * Committed bytes of NMT's categories other than the heap (fixed here) and "Other" (FFM and Unsafe, which is
     * where libraries' memory shows up).
     */
    private static long jvmTrackedBytes() {
        try {
            var name = new ObjectName("com.sun.management:type=DiagnosticCommand");
            var summary = (String) ManagementFactory.getPlatformMBeanServer().invoke(name, "vmNativeMemory",
                    new Object[]{new String[]{"summary", "scale=b"}}, new String[]{String[].class.getName()});
            long bytes = 0;
            for (var line : summary.split("\n")) {
                var m = NMT_CATEGORY.matcher(line);
                if (m.find() && !m.group(1).equals("Java Heap") && !m.group(1).equals("Other")) {
                    bytes += Long.parseLong(m.group(2));
                }
            }
            return bytes;
        } catch (Exception e) {
            throw new IllegalStateException("Native Memory Tracking is unavailable", e);
        }
    }

    /**
     * This process's memory, now or at its peak, as the kernel tracks it: on Linux the resident set
     * ({@code VmRSS}, {@code VmHWM}); on macOS the physical footprint, which also counts compressed pages, so it
     * does not drop when the system compresses the idle heap.
     */
    private static long memory(boolean peak) {
        try {
            var status = Path.of("/proc/self/status");
            if (Files.exists(status)) {
                String key = peak ? "VmHWM:" : "VmRSS:";
                for (var line : Files.readAllLines(status)) {
                    if (line.startsWith(key)) return Long.parseLong(line.replaceAll("[^0-9]", "")) * 1024;
                }
                throw new IllegalStateException("No " + key + " in " + status);
            }
            var footprint = new ProcessBuilder("footprint", "-f", "bytes", "-p",
                    String.valueOf(ProcessHandle.current().pid())).redirectErrorStream(true).start();
            var out = new String(footprint.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            footprint.waitFor();
            String key = peak ? "phys_footprint_peak:" : "phys_footprint:";
            for (var line : out.split("\n")) {
                if (line.trim().startsWith(key)) return Long.parseLong(line.replaceAll("[^0-9]", ""));
            }
            throw new IllegalStateException("No " + key + " in footprint output:\n" + out);
        } catch (IOException e) {
            throw new RuntimeException(e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException(e);
        }
    }
}
