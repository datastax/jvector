/*
 * Copyright DataStax, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.jbellis.jvector.graph.disk;

import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.disk.ByteBufferIndexWriter;
import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedVectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineAffineInt8Vectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedNVQ;
import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import org.junit.Test;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.EnumMap;
import java.util.List;
import java.util.stream.IntStream;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;

/**
 * A feature header embedded in a graph serializes its compressor at the graph's version, not at
 * {@link OnDiskGraphIndex#CURRENT_VERSION}, so a graph written at an older version is laid out as
 * that version wrote it.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestFeatureHeaderVersion extends RandomizedTest {
    private static final int DIMENSION = 32, MAX_DEGREE = 16;

    private interface Body {
        void write(IndexWriter out, int version) throws IOException;
    }

    @Test
    public void featureHeadersAreWrittenAtTheGraphVersion() throws IOException {
        var ravv = new ListRandomAccessVectorValues(TestUtil.createRandomVectors(512, DIMENSION), DIMENSION);
        var pq = ProductQuantization.compute(ravv, 8, 256, false);
        var nvq = NVQuantization.compute(ravv, 2);
        var ash = AsymmetricHashing.initialize(ravv, VectorSimilarityFunction.DOT_PRODUCT, AsymmetricHashing.RANDOM,
                AsymmetricHashing.HEADER_BITS + DIMENSION, 1);
        var fusedAsh = new FusedASH(MAX_DEGREE, ash);
        var aint8 = new AffineInt8Quantization(DIMENSION, VectorSimilarityFunction.DOT_PRODUCT,
                AffineInt8Quantization.meanOf(ravv, IntStream.range(0, ravv.size()).toArray(),
                        VectorSimilarityFunction.DOT_PRODUCT));
        int blockSize = fusedAsh.blockSize();

        // Each feature's header is its compressor at the graph's version, plus any fields of its own.
        var cases = List.of(
                new Case(FeatureId.FUSED_PQ, new FusedPQ(MAX_DEGREE, pq), pq::write),
                new Case(FeatureId.NVQ_VECTORS, new NVQ(nvq), nvq::write),
                new Case(FeatureId.SEPARATED_NVQ, new SeparatedNVQ(nvq, 1234L), (out, v) -> {
                    nvq.write(out, v);
                    out.writeLong(1234L);
                }),
                new Case(FeatureId.FUSED_ASH, fusedAsh, (out, v) -> {
                    ash.write(out, v);
                    out.writeInt(blockSize);
                }),
                // Full-precision vectors store their largest length from version 7: unknown until any are written.
                new Case(FeatureId.INLINE_VECTORS, new InlineVectors(DIMENSION), (out, v) -> {
                    if (v >= 7) out.writeFloat(Float.NaN);
                }),
                new Case(FeatureId.SEPARATED_VECTORS, new SeparatedVectors(DIMENSION, 4321L), (out, v) -> {
                    out.writeLong(4321L);
                    if (v >= 7) out.writeFloat(Float.NaN);
                }),
                // Int8 vectors arrive at version 7 and store their largest length like full-precision vectors.
                new Case(FeatureId.INLINE_BYTE_VECTORS, new InlineByteVectors(DIMENSION), (out, v) -> {
                    if (v >= 7) out.writeFloat(Float.NaN);
                }),
                new Case(FeatureId.SEPARATED_BYTE_VECTORS, new SeparatedByteVectors(DIMENSION, 4321L), (out, v) -> {
                    out.writeLong(4321L);
                    if (v >= 7) out.writeFloat(Float.NaN);
                }),
                // Inline AINT8 rows arrive at version 7; the header is the quantization.
                new Case(FeatureId.INLINE_AINT8_VECTORS, new InlineAffineInt8Vectors(aint8), aint8::write));

        for (int version = 2; version <= OnDiskGraphIndex.CURRENT_VERSION; version++) {
            var format = GraphIndexFormatFactory.forVersion(version);
            for (var c : cases) {
                if (!format.getSupportedFeatures().contains(c.id)) continue;
                var features = new EnumMap<FeatureId, Feature>(FeatureId.class);
                features.put(c.id, c.feature);
                byte[] written = bytes(out -> format.writeHeaderFeatures(out, features));
                int v = version;
                byte[] expected = bytes(out -> c.body.write(out, v));
                // The format's own framing (feature ids, counts) precedes the header.
                byte[] header = Arrays.copyOfRange(written, written.length - expected.length, written.length);
                assertArrayEquals(c.id + " at version " + version, expected, header);
                assertEquals(c.id + " header size at version " + version, expected.length, c.feature.headerSize(version));
            }
        }
    }

    private static final class Case {
        final FeatureId id;
        final Feature feature;
        final Body body;

        Case(FeatureId id, Feature feature, Body body) {
            this.id = id;
            this.feature = feature;
            this.body = body;
        }
    }

    private interface Writes {
        void to(IndexWriter out) throws IOException;
    }

    private static byte[] bytes(Writes writes) throws IOException {
        try (var out = ByteBufferIndexWriter.create(1024 * 1024, false)) {
            writes.to(out);
            ByteBuffer data = out.getWrittenData();
            byte[] result = new byte[data.remaining()];
            data.get(result);
            return result;
        }
    }
}
