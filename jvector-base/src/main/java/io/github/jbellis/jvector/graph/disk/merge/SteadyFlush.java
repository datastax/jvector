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

package io.github.jbellis.jvector.graph.disk.merge;

import java.io.Closeable;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.concurrent.atomic.LongAdder;

/**
 * Keeps a file that is being written through the operating system's cache moving to disk, and keeps what waits there
 * within a bound. Left alone, the system starts writing only when a tenth of memory is waiting, or when the writer forces
 * the file at its end, so a large output is first collected in memory and then written with nothing else going on. Here a
 * thread forces the file over and over from the start, and writers that announce their output through
 * {@link #handOver} wait while more than the bound has not reached the disk.
 */
final class SteadyFlush implements Closeable {
    private final FileChannel file;
    private final Thread thread;
    private final long maxUnwritten;
    private final LongAdder handedOver = new LongAdder();
    private volatile long durable; // of what was handed over
    private volatile boolean stopped;
    private volatile IOException failure;

    /** Starts flushing {@code path}, which exists, without a bound. */
    SteadyFlush(Path path) throws IOException {
        this(path, Long.MAX_VALUE);
    }

    SteadyFlush(Path path, long maxUnwritten) throws IOException {
        this.maxUnwritten = maxUnwritten;
        file = FileChannel.open(path, StandardOpenOption.WRITE);
        thread = Workers.daemon(() -> {
            try {
                while (!stopped) {
                    // Counted before the force, so all of it that was written by then is on disk after.
                    long upTo = handedOver.sum();
                    file.force(false);
                    synchronized (this) {
                        durable = upTo;
                        notifyAll();
                    }
                    if (handedOver.sum() == upTo) Thread.sleep(5);
                }
            } catch (IOException e) {
                failure = e;
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } finally {
                stopped = true;
                synchronized (this) {
                    notifyAll();
                }
            }
        }, "steady-flush");
        thread.start();
    }

    /**
     * Announces {@code bytes} that the calling thread is about to write, and waits until they fit within the bound. What
     * is announced but still in the writer's own buffers may be taken for written, so the bound is only exact to those.
     */
    void handOver(long bytes) throws IOException {
        handedOver.add(bytes);
        if (handedOver.sum() - durable <= maxUnwritten) return;
        synchronized (this) {
            try {
                while (!stopped && handedOver.sum() - durable > maxUnwritten) wait();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException(e);
            }
        }
        if (failure != null) throw new IOException("the output could not be flushed", failure);
    }

    /** Stops flushing; what is not on disk by now is the writer's to force. */
    @Override
    public void close() throws IOException {
        stopped = true;
        try {
            thread.join(); // not interrupted: that would close the channel under a force
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        file.close();
        if (failure != null) throw failure;
    }
}
