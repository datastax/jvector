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

import jdk.jfr.Recording;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordedMethod;
import jdk.jfr.consumer.RecordedObject;
import jdk.jfr.consumer.RecordingFile;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.function.BiConsumer;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Fresh JVMs for the Panama boxing tests, and the JFR recording they use to find Vector API objects on the heap.
 * Compiled code keeps vectors, masks and shuffles in registers, so any such object a warm JVM allocates was boxed.
 */
final class ForkedPanamaJvms {
    private ForkedPanamaJvms() {}

    /**
     * JVMs take these in turn: the Panama provider with and without the native module (whose JDK 22
     * support decodes PQ codes from memory segments), and the native provider, which runs Panama code wherever it
     * has no native kernel. The native provider is left out where it cannot load.
     */
    private static final String[] PROVIDERS = {"panama", "panama-heap", "native"};

    // Panama classes by name: the native module's classes are absent from panama-heap JVMs
    private static final Set<String> PANAMA_CLASSES = Set.of("io.github.jbellis.jvector.vector.PanamaVectorUtilSupport",
            "io.github.jbellis.jvector.vector.Panama22VectorUtilSupport", "io.github.jbellis.jvector.vector.PanamaASHKernels",
            "io.github.jbellis.jvector.vector.PanamaASHProjection", "io.github.jbellis.jvector.vector.PanamaASHProjection$Int8",
            "io.github.jbellis.jvector.vector.PanamaASHProjection$Fp16");

    /** The provider of the {@code turn}-th JVM, counting from 1; the native one only if {@code withNative}. */
    static String provider(int turn, boolean withNative) {
        boolean useNative = withNative && VectorizationProvider.getInstance() instanceof NativeVectorizationProvider;
        return PROVIDERS[(turn - 1) % (useNative ? PROVIDERS.length : PROVIDERS.length - 1)];
    }

    /** A command that runs {@code main} with these JVM options and arguments on the provider. */
    static List<String> command(String provider, List<String> options, Class<?> main, String... args) throws Exception {
        String classPath = System.getProperty("java.class.path");
        if (provider.endsWith("-heap")) {
            // Without the native module's classes the Panama provider falls back to its JDK 20 support
            String nativeClasses = Path.of(Panama22VectorUtilSupport.class.getProtectionDomain().getCodeSource()
                    .getLocation().toURI()).toString();
            classPath = String.join(File.pathSeparator, Arrays.stream(classPath.split(File.pathSeparator))
                    .filter(e -> !Path.of(e).toAbsolutePath().toString().equals(nativeClasses)).toArray(String[]::new));
        }
        List<String> command = new ArrayList<>(List.of(
                System.getProperty("java.home") + File.separator + "bin" + File.separator + "java",
                "--add-modules", "jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED",
                "-Djvector.vectorization_provider=" + provider.replace("-heap", ""), "-cp", classPath));
        command.addAll(options);
        command.add(main.getName());
        command.addAll(List.of(args));
        return command;
    }

    /** Runs the command and returns its output, failing on a timeout or an exit status other than 0. */
    static String run(List<String> command, String where) throws IOException, InterruptedException {
        Process process = new ProcessBuilder(command).redirectErrorStream(true).start();
        StringBuilder output = new StringBuilder();
        try (var reader = new BufferedReader(new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8))) {
            for (String line; (line = reader.readLine()) != null; ) output.append(line).append('\n');
        }
        assertTrue(process.waitFor(10, TimeUnit.MINUTES), where + " timed out");
        assertEquals(0, process.exitValue(), where + " failed:\n" + output);
        return output.toString();
    }

    /** Runs the tasks a few at a time (each JVM compiles and encodes on several threads) and rethrows a failure. */
    static void inParallel(List<Callable<Void>> tasks) throws Exception {
        ExecutorService pool = Executors.newFixedThreadPool(Math.max(1, Runtime.getRuntime().availableProcessors() / 4));
        try {
            List<Future<Void>> futures = new ArrayList<>();
            for (var task : tasks) futures.add(pool.submit(task));
            for (var future : futures) future.get();
        } finally {
            pool.shutdownNow();
        }
    }

    /**
     * Starts recording allocations and compilations. Allocations are not sampled: there is an event for every new
     * thread-local allocation buffer and for every allocation outside one.
     */
    static Recording record() {
        var recording = new Recording();
        recording.enable("jdk.ObjectAllocationInNewTLAB");
        recording.enable("jdk.ObjectAllocationOutsideTLAB");
        recording.enable("jdk.Compilation").withoutThreshold();
        recording.enable("jdk.CompilerInlining");
        recording.start();
        return recording;
    }

    /**
     * Reads a recording: each allocation that started a buffer with a Vector API object, at its time with the
     * buffer's size (which stands for the bytes the thread allocates until its next event), and each Panama method
     * compiled or inlined, as class.name(descriptor).
     */
    static void read(Path jfr, BiConsumer<Instant, Long> vectorAllocation, Consumer<String> compiledPanamaMethod)
            throws IOException {
        for (RecordedEvent e : RecordingFile.readAllEvents(jfr)) {
            switch (e.getEventType().getName()) {
                case "jdk.ObjectAllocationInNewTLAB":
                case "jdk.ObjectAllocationOutsideTLAB":
                    if (e.getClass("objectClass").getName().startsWith("jdk.incubator.vector.")) {
                        vectorAllocation.accept(e.getStartTime(),
                                e.hasField("tlabSize") ? e.getLong("tlabSize") : e.getLong("allocationSize"));
                    }
                    break;
                case "jdk.Compilation": {
                    RecordedMethod m = e.getValue("method");
                    String type = m.getType().getName();
                    if (e.getBoolean("succeded") && PANAMA_CLASSES.contains(type)) {
                        compiledPanamaMethod.accept(type + "." + m.getName() + m.getDescriptor());
                    }
                    break;
                }
                case "jdk.CompilerInlining": {
                    RecordedObject callee = e.getValue("callee");
                    String type = callee.getString("type").replace('/', '.');
                    if (e.getBoolean("succeeded") && PANAMA_CLASSES.contains(type)) {
                        compiledPanamaMethod.accept(type + "." + callee.getString("name") + callee.getString("descriptor"));
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }
}
