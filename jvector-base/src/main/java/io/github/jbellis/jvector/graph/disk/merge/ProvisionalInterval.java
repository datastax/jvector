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

import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * An interval's edges between Phase 1 and Phase 3. It is the image of its file, so it is written and read in one transfer. The vectors are not in it: Phase 3 reads
 * them again from the sorted runs, because the device reads twice as fast as it writes.
 */
final class ProvisionalInterval {
    private final int nodeBytes;
    private final byte[] image;
    private Disk.Batch writing;
    private FileChannel file;
    private Path path;
    private long size;

    ProvisionalInterval(MergeLayout layout) {
        nodeBytes = Integer.BYTES * (1 + layout.degree);
        image = new byte[Math.multiplyExact(layout.intervalNodes, nodeBytes)];
    }

    static long bytes(MergeLayout layout) {
        return (long) layout.intervalNodes * Integer.BYTES * (1 + layout.degree);
    }

    void setCount(int i, int count) {
        MergeLayout.putInt(image, i * nodeBytes, count);
    }

    void setEdge(int i, int e, int position) {
        MergeLayout.putInt(image, i * nodeBytes + Integer.BYTES * (1 + e), position);
    }

    int count(int i) {
        return MergeLayout.getInt(image, i * nodeBytes);
    }

    int edge(int i, int e) {
        return MergeLayout.getInt(image, i * nodeBytes + Integer.BYTES * (1 + e));
    }

    /** Starts writing the first {@code nodes} nodes; the image must not change until {@link #finishWrite}. */
    void startWrite(Path path, int nodes, Disk disk) throws IOException {
        this.path = path;
        size = (long) nodes * nodeBytes;
        file = Disk.create(path);
        writing = disk.new Batch();
        writing.write(file, 0, image, 0, (int) size);
    }

    void finishWrite() throws IOException {
        if (writing == null) return;
        try (FileChannel ch = file) {
            writing.await();
        }
        writing = null;
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.WRITE)) {
            ch.truncate(size);
        }
    }

    void read(Path path, Disk disk) throws IOException {
        try (FileChannel ch = Disk.openForRead(path)) {
            var batch = disk.new Batch();
            batch.read(ch, 0, image, 0, (int) ch.size());
            batch.await();
        }
    }
}
