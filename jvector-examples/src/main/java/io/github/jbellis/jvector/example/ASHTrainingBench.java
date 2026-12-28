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
import io.github.jbellis.jvector.example.benchmarks.datasets.BaseVectorLoading;
import io.github.jbellis.jvector.example.benchmarks.datasets.DataSets;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.io.UncheckedIOException;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import javax.management.ObjectName;

/**
 * Times ASH training alone: {@code AsymmetricHashing.initialize} on a dataset's base vectors, several times in one
 * JVM, with the BLAS thread count set by the physical-core pool, as BenchYAML trains outside its construction pool.
 * For each run it prints:
 * <ul>
 *   <li>the training time: the wall time of {@code initialize}, which BenchYAML records as
 *       {@code index_quant_time_s};</li>
 *   <li>the ITQ loop time, from the {@code ASH ITQ training finished in ... s} log line;</li>
 *   <li>the peak of Native Memory Tracking's "Other" category so far, where JDK arena allocations are counted,
 *       when the JVM runs with {@code -XX:NativeMemoryTracking=summary}.</li>
 * </ul>
 * It also prints how training reaches BLAS and LAPACK, from JVector's log line where it writes one.
 * <p>
 * Usage: {@code ASHTrainingBench <dataset> [--runs 3] [--bits 2] [--dims D/2] [--landmarks 1]
 * [--optimizer itq|random]}. {@code --dims} is the projected dimension; the code is
 * {@code 40 + bits * dims} bits, so the defaults on openai-3072-1m give 389-byte codes. Base vectors are
 * preloaded unless {@code -Djvector.dataset_loader=buffered}. Only APIs JVector 4.1.0-rc.2 already has are used,
 * so the same file runs on earlier commits for a before-and-after comparison.
 */
public class ASHTrainingBench {
    private static final Pattern ITQ_LOOP = Pattern.compile("ASH ITQ training finished in ([0-9.]+) s");
    private static final Pattern BACKEND = Pattern.compile("ASH training uses BLAS and LAPACK through (.*)");

    public static void main(String[] args) throws Exception {
        // Capture console output before anything initializes logging (imports load no classes), so the log lines
        // can be read back.
        var captured = new ByteArrayOutputStream();
        System.setOut(tee(System.out, captured));
        System.setErr(tee(System.err, captured));

        if (args.length == 0 || args[0].startsWith("--")) {
            System.err.println("Usage: ASHTrainingBench <dataset> [--runs 3] [--bits 2] [--dims D/2] [--landmarks 1]"
                    + " [--optimizer itq|random]");
            System.exit(2);
        }
        String datasetName = args[0];
        int runs = 3, bits = 2, dims = -1, landmarks = 1;
        String optimizerName = "itq";
        for (int i = 1; i < args.length; i += 2) {
            if (i + 1 >= args.length) throw new IllegalArgumentException("Missing value for " + args[i]);
            String value = args[i + 1];
            switch (args[i]) {
                case "--runs": runs = Integer.parseInt(value); break;
                case "--bits": bits = Integer.parseInt(value); break;
                case "--dims": dims = Integer.parseInt(value); break;
                case "--landmarks": landmarks = Integer.parseInt(value); break;
                case "--optimizer": optimizerName = value.toLowerCase(Locale.ROOT); break;
                default: throw new IllegalArgumentException("Unknown option " + args[i]);
            }
        }
        int optimizer;
        switch (optimizerName) {
            case "itq": optimizer = AsymmetricHashing.ITQ; break;
            case "random": optimizer = AsymmetricHashing.RANDOM; break;
            default: throw new IllegalArgumentException("--optimizer must be itq or random, got " + optimizerName);
        }

        var loading = BaseVectorLoading.forBenchmark();
        try (var dataset = DataSets
                .loadDataSet(datasetName, loading)
                .orElseThrow(() -> new IllegalArgumentException("Unknown dataset: " + datasetName))
                .getDataSet()) {
            var base = dataset.getBaseRavv();
            if (dims < 0) dims = base.dimension() / 2;
            int encodedBits = AsymmetricHashing.HEADER_BITS + bits * dims;
            var pool = PhysicalCoreExecutor.pool();
            System.out.printf(Locale.ROOT, "%s: %,d vectors x %d dimensions, %s; ASH %s, %d landmark(s), %d bit(s) x %d"
                            + " dimensions = %d-byte codes; %d BLAS threads; Java %s%n",
                    datasetName, base.size(), base.dimension(), dataset.getSimilarityFunction(),
                    optimizerName.toUpperCase(Locale.ROOT), landmarks, bits, dims, encodedBits / 8,
                    pool.getParallelism(), Runtime.version());
            String nmt = nativeMemorySummary();
            if (nmt == null) {
                System.out.println("Native memory: not tracked; run with -XX:NativeMemoryTracking=summary to report it.");
            }

            var results = new ArrayList<double[]>(); // training s, ITQ loop s, Other peak MB
            for (int run = 1; run <= runs; run++) {
                int mark = captured.size();
                long start = System.nanoTime();
                AsymmetricHashing.initialize(base,
                        dataset.getSimilarityFunction(), optimizer, encodedBits, landmarks, bits, pool);
                double seconds = (System.nanoTime() - start) / 1e9;
                String log = captured.toString(StandardCharsets.UTF_8).substring(Math.min(mark, captured.size()));
                Matcher loop = ITQ_LOOP.matcher(log);
                double itq = loop.find() ? Double.parseDouble(loop.group(1)) : Double.NaN;
                double peak = otherPeakMegabytes(nativeMemorySummary());
                results.add(new double[] {seconds, itq, peak});
                System.out.printf(Locale.ROOT, "run %d: training %.1f s, ITQ loop %s s, native Other peak %s%n",
                        run, seconds, Double.isNaN(itq) ? "n/a" : String.format(Locale.ROOT, "%.1f", itq),
                        Double.isNaN(peak) ? "n/a" : String.format(Locale.ROOT, "%.0f MB", peak));
            }

            Matcher backend = BACKEND.matcher(captured.toString(StandardCharsets.UTF_8));
            String path = backend.find() ? backend.group(1).trim()
                    : "netlib (" + BLAS.getInstance().getClass().getSimpleName() + ", "
                      + LAPACK.getInstance().getClass().getSimpleName() + ")";
            System.out.println();
            System.out.println("BLAS and LAPACK: " + path);
            System.out.println(summary(results));
        }
    }

    /** One line per metric: every run, then the median. */
    private static String summary(List<double[]> results) {
        String[] names = {"training (s)", "ITQ loop (s)", "native Other peak (MB)"};
        var out = new StringBuilder();
        for (int metric = 0; metric < names.length; metric++) {
            var values = new ArrayList<Double>();
            for (double[] r : results) values.add(r[metric]);
            var line = new StringBuilder(String.format(Locale.ROOT, "%-24s", names[metric]));
            for (int i = 0; i < values.size(); i++) {
                line.append(i == 0 ? "" : " / ").append(format(values.get(i), metric));
            }
            var sorted = new ArrayList<>(values);
            sorted.sort(null);
            int half = sorted.size() / 2;
            double median = sorted.size() % 2 == 1 ? sorted.get(half) : (sorted.get(half - 1) + sorted.get(half)) / 2;
            line.append("   median ").append(format(median, metric));
            out.append(line).append('\n');
        }
        return out.toString().stripTrailing();
    }

    private static String format(double value, int metric) {
        if (Double.isNaN(value)) return "n/a";
        return String.format(Locale.ROOT, metric == 2 ? "%.0f" : "%.1f", value);
    }

    /** Native Memory Tracking's summary, or null when the JVM does not track native memory. */
    private static String nativeMemorySummary() {
        try {
            var server = ManagementFactory.getPlatformMBeanServer();
            var name = new ObjectName("com.sun.management:type=DiagnosticCommand");
            String text = (String) server.invoke(name, "vmNativeMemory", new Object[] {new String[] {"summary"}},
                    new String[] {String[].class.getName()});
            return text == null || text.contains("not enabled") ? null : text;
        } catch (Exception e) {
            return null;
        }
    }

    /**
     * The "Other" category's peak malloc in MB, from a summary such as
     * {@code - Other (reserved=..KB, committed=..KB)} followed by {@code (malloc=41003KB #12) (peak=41011KB #15)};
     * a category at its peak prints {@code (at peak)} instead.
     */
    static double otherPeakMegabytes(String summary) {
        if (summary == null) return Double.NaN;
        Matcher m = Pattern.compile("-\\s+Other \\(reserved=[^\\n]*\\n\\s*\\(malloc=(\\d+)KB[^\\n]*").matcher(summary);
        if (!m.find()) return Double.NaN;
        Matcher peak = Pattern.compile("\\(peak=(\\d+)KB").matcher(m.group());
        long kilobytes = peak.find() ? Long.parseLong(peak.group(1)) : Long.parseLong(m.group(1));
        return kilobytes / 1024.0;
    }

    /** Writes to both the original stream and the capture. */
    private static PrintStream tee(PrintStream original, OutputStream capture) {
        return new PrintStream(new OutputStream() {
            @Override
            public void write(int b) {
                original.write(b);
                synchronized (capture) {
                    try { capture.write(b); } catch (IOException e) { throw new UncheckedIOException(e); }
                }
            }

            @Override
            public void write(byte[] b, int off, int len) {
                original.write(b, off, len);
                synchronized (capture) {
                    try { capture.write(b, off, len); } catch (IOException e) { throw new UncheckedIOException(e); }
                }
            }

            @Override
            public void flush() {
                original.flush();
            }
        }, true, StandardCharsets.UTF_8);
    }
}
