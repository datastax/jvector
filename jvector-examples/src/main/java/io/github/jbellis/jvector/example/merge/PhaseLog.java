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

package io.github.jbellis.jvector.example.merge;

import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Prints, per phase: wall time; what the working directory's device transferred, from the kernel's counters; the share
 * of the wall time that transfer needs at the device's own bandwidth, which is 100% when the phase is limited by I/O
 * alone; requests per second and their mean size, which tell bandwidth from IOPS as the limit; the processors in use;
 * and peak memory. Memory is the process's anonymous resident set (heap, JVM and native
 * allocations), and what waits in the file cache to be written, both sampled every 10 ms. Without /proc only times are measured.
 */
final class PhaseLog implements AutoCloseable {
    private static final Path STATUS = Path.of("/proc/self/status"), DISKSTATS = Path.of("/proc/diskstats"), MEMINFO = Path.of("/proc/meminfo");
    private static final com.sun.management.OperatingSystemMXBean OS =
            (com.sun.management.OperatingSystemMXBean) ManagementFactory.getOperatingSystemMXBean();

    private static final class Mark {
        long nanos, cpu, read, written, requests;
    }

    private final long device;
    private final double readBandwidth, writeBandwidth;
    private final AtomicLong phasePeak = new AtomicLong(), unwrittenPeak = new AtomicLong();
    private final Thread sampler;
    private volatile boolean stopped;
    private final Mark begin;
    private Mark last;
    private long peak, mostUnwritten;
    private double limitedSeconds;

    /** @param readMb, writeMb the device's sustained bandwidth in MB/s */
    PhaseLog(Path dir, double readMb, double writeMb) {
        readBandwidth = readMb * 1e6;
        writeBandwidth = writeMb * 1e6;
        long dev = -1;
        try {
            if (Files.exists(DISKSTATS)) dev = (Long) Files.getAttribute(dir.toAbsolutePath(), "unix:dev");
        } catch (IOException | UnsupportedOperationException | IllegalArgumentException e) {
            // transfers are reported as 0
        }
        device = dev;
        begin = last = mark();
        sampler = new Thread(() -> {
            while (!stopped) {
                phasePeak.accumulateAndGet(anonymousKb(), Math::max);
                unwrittenPeak.accumulateAndGet(unwrittenKb(), Math::max);
                try {
                    Thread.sleep(10);
                } catch (InterruptedException e) {
                    return;
                }
            }
        }, "memory-sampler");
        sampler.setDaemon(true);
        sampler.start();
    }

    private Mark mark() {
        Mark m = new Mark();
        m.nanos = System.nanoTime();
        m.cpu = OS.getProcessCpuTime();
        if (device < 0) return m;
        long major = device >>> 8 & 0xfff, minor = device & 0xff | device >>> 12 & 0xfff00;
        try {
            for (String line : Files.readAllLines(DISKSTATS)) {
                String[] f = line.trim().split("\\s+");
                if (Long.parseLong(f[0]) == major && Long.parseLong(f[1]) == minor) {
                    m.read = Long.parseLong(f[5]) * 512;
                    m.written = Long.parseLong(f[9]) * 512;
                    m.requests = Long.parseLong(f[3]) + Long.parseLong(f[7]);
                }
            }
        } catch (IOException e) {
            // reported as 0
        }
        return m;
    }

    /** What the system's file cache holds that is not on disk yet, for all processes. */
    private static long unwrittenKb() {
        try {
            if (!Files.exists(MEMINFO)) return 0;
            long kb = 0;
            for (String line : Files.readAllLines(MEMINFO)) {
                if (line.startsWith("Dirty:") || line.startsWith("Writeback:")) kb += Long.parseLong(line.replaceAll("\\D", ""));
            }
            return kb;
        } catch (IOException e) {
            return 0;
        }
    }

    private static long anonymousKb() {
        try {
            if (!Files.exists(STATUS)) return 0;
            for (String line : Files.readAllLines(STATUS)) {
                if (line.startsWith("RssAnon:")) return Long.parseLong(line.replaceAll("\\D", ""));
            }
        } catch (IOException e) {
            // the process is going away
        }
        return 0;
    }

    void phase(String name) {
        Mark now = mark();
        long kb = Math.max(phasePeak.getAndSet(0), anonymousKb());
        long unwritten = unwrittenPeak.getAndSet(0);
        peak = Math.max(peak, kb);
        mostUnwritten = Math.max(mostUnwritten, unwritten);
        print("PHASE", name, last, now, kb, unwritten);
        last = now;
    }

    private void print(String kind, String name, Mark from, Mark to, long kb, long unwritten) {
        double s = (to.nanos - from.nanos) / 1e9, read = to.read - from.read, written = to.written - from.written;
        // Reads and writes hardly slow each other down on this kind of device, so the larger share is what binds.
        double limited = Math.max(read / readBandwidth, written / writeBandwidth);
        if (kind.equals("PHASE")) limitedSeconds += Math.min(s, limited);
        else limited = limitedSeconds; // phases follow each other, so their I/O times add up
        long requests = to.requests - from.requests;
        System.out.printf("%s %-22s %6.2f s | read %6.0f MB (%4.0f MB/s) | written %6.0f MB (%4.0f MB/s) | I/O-bound %3.0f%% | %6.0f IOPS of %3.0f KB | %4.1f cores | %4d MB RAM | %4d MB unwritten%n",
                kind, name, s, read / 1e6, read / 1e6 / s, written / 1e6, written / 1e6 / s, 100 * limited / s, requests / s, requests == 0 ? 0 : (read + written) / requests / 1024,
                (to.cpu - from.cpu) / 1e9 / s, kb >> 10, unwritten >> 10);
    }

    @Override
    public void close() {
        stopped = true;
        sampler.interrupt();
        print("TOTAL", "", begin, mark(), peak, mostUnwritten);
    }
}
