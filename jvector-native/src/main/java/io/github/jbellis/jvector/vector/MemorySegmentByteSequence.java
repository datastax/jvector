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

import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.types.ByteSequence;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.Buffer;
import java.nio.ByteOrder;

/**
 * ByteSequence implementation backed by an on-heap MemorySegment.
 */
public class MemorySegmentByteSequence implements ByteSequence<MemorySegment> {
    private static final long SHALLOW_BYTES = RamUsageEstimator.shallowSizeOfInstance(MemorySegmentByteSequence.class);
    private static final long SEGMENT_AND_SCOPE_BYTES;
    static {
        // All instances are byte-array heap segments, including slices. Resolve their JVM
        // layouts once, without retaining the probe or creating Optionals during reporting.
        var probe = MemorySegment.ofArray(new byte[0]);
        SEGMENT_AND_SCOPE_BYTES = RamUsageEstimator.shallowSizeOf(probe)
                + RamUsageEstimator.shallowSizeOf(probe.scope());
    }

    private final MemorySegment segment;
    // Reuse the original int slot: slices need the full retained array length, while
    // their visible length is already available from segment.byteSize().
    private final int backingLength;

    private static final ValueLayout.OfShort LITTLE_ENDIAN_SHORT_LAYOUT_UNALIGNED = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    MemorySegmentByteSequence(int length) {
        this.backingLength = length;
        segment = MemorySegment.ofArray(new byte[length]);
    }

    MemorySegmentByteSequence(Buffer data) {
        this(data.remaining());
        segment.copyFrom(MemorySegment.ofBuffer(data));
    }

    MemorySegmentByteSequence(byte[] data) {
        this.segment = MemorySegment.ofArray(data);
        this.backingLength = data.length;
    }

    private MemorySegmentByteSequence(MemorySegment segment, int backingLength) {
        this.segment = segment;
        this.backingLength = backingLength;
    }

    @Override
    public long ramBytesUsed() {
        // All constructors create a heap byte-array segment. A slice retains the full array,
        // not just its visible range. Its scope is a per-buffer keep-alive object.
        return SHALLOW_BYTES + SEGMENT_AND_SCOPE_BYTES
                + RamUsageEstimator.alignObjectSize((long) RamUsageEstimator.NUM_BYTES_ARRAY_HEADER + backingLength);
    }

    @Override
    public void copyFrom(ByteSequence<?> src, int srcOffset, int destOffset, int length) {
        MemorySegmentByteSequence csrc = (MemorySegmentByteSequence) src;
        segment.asSlice(destOffset, length).copyFrom(csrc.segment.asSlice(srcOffset, length));
    }

    @Override
    public MemorySegment get() {
        return segment;
    }

    @Override
    public int offset() {
        return 0;
    }

    @Override
    public byte get(int n) {
        return segment.get(ValueLayout.JAVA_BYTE, n);
    }

    @Override
    public void set(int n, byte value) {
        segment.set(ValueLayout.JAVA_BYTE, n, value);
    }

    @Override
    public void zero() {
        segment.fill((byte) 0);
    }

    @Override
    public int length() {
        return (int) segment.byteSize();
    }

    @Override
    public ByteSequence<MemorySegment> copy() {
        MemorySegmentByteSequence copy = new MemorySegmentByteSequence(length());
        copy.copyFrom(this, 0, 0, length());
        return copy;
    }

    @Override
    public MemorySegmentByteSequence slice(int offset, int length) {
        return new MemorySegmentByteSequence(segment.asSlice(offset, length), backingLength);
    }

    @Override
    public String toString() {
        int length = length();
        StringBuilder sb = new StringBuilder();
        sb.append("[");
        for (int i = 0; i < Math.min(length, 25); i++) {
            sb.append(get(i));
            if (i < length - 1) {
                sb.append(", ");
            }
        }
        if (length > 25) {
            sb.append("...");
        }
        sb.append("]");
        return sb.toString();
    }

    @Override
    public boolean equals(Object o) {
        return this.equalTo(o);
    }

    @Override
    public int hashCode() {
        return this.getHashCode();
    }
}
