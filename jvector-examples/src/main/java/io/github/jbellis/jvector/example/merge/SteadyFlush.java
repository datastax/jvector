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

import java.io.Closeable;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * Keeps a file that is being written through the operating system's cache moving to disk. Left alone, the system starts
 * writing only when a tenth of memory is waiting, or when the writer forces the file at its end, so a large output is
 * first collected in memory and then written with nothing else going on. Forcing it over and over from the start lets
 * the disk write while the rest of the output is still being produced, and bounds what waits in memory.
 */
final class SteadyFlush implements Closeable {
    private final FileChannel file;
    private final Thread thread;
    private volatile boolean stopped;
    private volatile IOException failure;

    /** Starts flushing {@code path}, which exists. */
    SteadyFlush(Path path) throws IOException {
        file = FileChannel.open(path, StandardOpenOption.WRITE);
        thread = Workers.daemon(() -> {
            try {
                while (!stopped) {
                    file.force(false);
                    Thread.sleep(5);
                }
            } catch (IOException e) {
                failure = e;
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }, "steady-flush");
        thread.start();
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
