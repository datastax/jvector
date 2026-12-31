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
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.IntConsumer;
import java.util.function.IntFunction;

/** A fixed set of threads that share out consecutive blocks of a range. */
final class Workers implements Closeable {
    interface BlockTask<S> {
        void run(S scratch, int from, int to) throws IOException;
    }

    final int threads;
    private final ExecutorService pool;

    Workers(String name, int threads) {
        this.threads = threads;
        this.pool = Executors.newFixedThreadPool(threads, r -> daemon(r, name));
    }

    static Thread daemon(Runnable r, String name) {
        Thread t = new Thread(r, name);
        t.setDaemon(true);
        return t;
    }

    /** Runs {@code task} over the blocks of {@code [from, to)}, giving worker w the scratch {@code scratch.apply(w)}. */
    <S> void forEachBlock(int from, int to, int block, IntFunction<S> scratch, BlockTask<S> task) throws IOException {
        var next = new AtomicInteger();
        int blocks = (int) (((long) to - from + block - 1) / block);
        List<Future<?>> running = new ArrayList<>();
        for (int t = 0; t < Math.min(threads, blocks); t++) {
            int worker = t;
            running.add(pool.submit(() -> {
                try {
                    S s = scratch.apply(worker);
                    for (int b = next.getAndIncrement(); b < blocks; b = next.getAndIncrement()) {
                        int start = from + b * block;
                        task.run(s, start, (int) Math.min(to, (long) start + block));
                    }
                } catch (Throwable e) {
                    next.set(blocks); // let the other workers stop early
                    throw e;
                }
                return null;
            }));
        }
        IOException failure = null;
        for (var f : running) {
            try {
                await(f);
            } catch (IOException e) {
                if (failure == null) failure = e;
                else failure.addSuppressed(e);
            }
        }
        if (failure != null) throw failure;
    }

    /** Runs {@code task} for each of {@code [0, n)}, for tasks that do no I/O. */
    void forEach(int n, IntConsumer task) {
        try {
            forEachBlock(0, n, 1, w -> null, (none, i, end) -> task.accept(i));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static void await(Future<?> f) throws IOException {
        try {
            f.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException(e);
        } catch (ExecutionException e) {
            throw new IOException(e.getCause());
        }
    }

    @Override
    public void close() {
        pool.shutdownNow();
    }
}
