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
package io.github.jbellis.jvector.quantization;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import io.github.jbellis.jvector.disk.ByteBufferIndexWriter;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;

/**
 * ASH codes as rows: a row holds what {@link AsymmetricHashing.QuantizedVector#write} writes, plus the centered offset;
 * a {@link ASHCodeRows.Run} over rows scores like the {@link ASHVectors} the model encodes directly, asymmetrically
 * through a {@link ASHCodeRows.CellScorer} and symmetrically through {@link ASHSymmetricScorer}.
 */
@com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope(com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope.Scope.NONE)
public class TestASHCodeRows extends RandomizedTest {
    private static final io.github.jbellis.jvector.vector.types.VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();

    @Test
    public void rowsRoundTripAndScoreLikeTheModel() throws Exception {
        for (int bits : new int[] {2, 4}) {
            int dim = 64, n = 300;
            List<VectorFloat<?>> vectors = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                var v = vts.createFloatVector(dim);
                for (int d = 0; d < dim; d++) v.set(d, (float) randomGaussian());
                vectors.add(v);
            }
            var ravv = new ListRandomAccessVectorValues(vectors, dim);
            var ash = AsymmetricHashing.initialize(ravv, VectorSimilarityFunction.DOT_PRODUCT, AsymmetricHashing.ITQ,
                                                   AsymmetricHashing.HEADER_BITS + bits * dim, 1, bits, PhysicalCoreExecutor.pool());
            ASHVectors direct = ash.encodeAll(ravv, PhysicalCoreExecutor.pool());

            // rows: the serialized code (byte-identical to QuantizedVector.write) then the centered offset
            int rowBytes = ASHCodeRows.rowBytes(ash);
            var compressor = ASHCodeRows.compressor(ash);
            assertEquals(rowBytes, compressor.compressedVectorSize());
            byte[] rows = new byte[n * rowBytes];
            var run = new ASHCodeRows.Run(ash, n);
            for (int i = 0; i < n; i++) {
                var row = vts.createByteSequence(rowBytes);
                compressor.encodeTo(vectors.get(i), row);
                for (int b = 0; b < rowBytes; b++) rows[i * rowBytes + b] = row.get(b);
                var code = ash.encode(vectors.get(i));
                var out = ByteBufferIndexWriter.create(rowBytes - Float.BYTES, false);
                code.write(out, ash.quantizedDim, ash.bitsPerDimension);
                byte[] expected = java.util.Arrays.copyOf(out.getBuffer().array(), rowBytes - Float.BYTES);
                assertArrayEquals("row " + i + " at " + bits + " bits", expected, java.util.Arrays.copyOfRange(rows, i * rowBytes, i * rowBytes + rowBytes - Float.BYTES));
                assertEquals(ash.centeredOffset(code), ASHCodeRows.centeredOffset(ash, rows, i * rowBytes), 0f);
                if (i % 2 == 0) run.add(rows, i * rowBytes); else run.add(ByteBuffer.wrap(rows), i * rowBytes);
            }
            assertEquals(n, run.size());
            // the block encoder (the pre-encode's path) writes the same rows as one vector at a time
            VectorFloat<?>[] block = vectors.toArray(new VectorFloat<?>[0]);
            ByteSequence<?>[] blockRows = new ByteSequence<?>[n];
            for (int i = 0; i < n; i++) blockRows[i] = vts.createByteSequence(rowBytes);
            compressor.encodeTo(block, n, blockRows);
            for (int i = 0; i < n; i++) {
                for (int b = 0; b < rowBytes; b++) assertEquals("block row " + i + " byte " + b, rows[i * rowBytes + b], blockRows[i].get(b));
            }

            // The rows carry fp16 headers, as the model's own serialization does, so the reference is the model's score
            // function over the same rows' codes (an ASHVectors over the run), and the in-memory encoding agrees to the
            // header rounding.
            ASHVectors fromRows = run.vectors();
            var preparer = new ASHCodeRows.QueryPreparer(ash);
            var query = preparer.newQuery();
            var scores = new float[n];
            var one = new float[1];
            var cell = run.scorer();
            for (int q = 0; q < 5; q++) {
                preparer.prepare(vectors.get(q), query);
                cell.score(query, scores);
                var reference = fromRows.scoreFunctionFor(vectors.get(q), VectorSimilarityFunction.DOT_PRODUCT);
                var inMemory = direct.scoreFunctionFor(vectors.get(q), VectorSimilarityFunction.DOT_PRODUCT);
                for (int i = 0; i < n; i++) {
                    assertEquals("asymmetric " + q + " vs " + i, reference.similarityTo(i), scores[i], 1e-5f);
                    assertEquals("row vs in-memory " + q + " vs " + i, inMemory.similarityTo(i), scores[i], 0.02f * Math.abs(inMemory.similarityTo(i)) + 1e-3f);
                    assertEquals(scores[i], cell.score(query, i, one), 1e-6f);
                }
            }
            // symmetric: the run's stored centered offsets give the same pair scores as offsets computed from the rows' codes
            var stored = new ASHSymmetricScorer(fromRows);
            var recomputed = new ASHSymmetricScorer(new ASHVectors(ash, fromRows.codes, null));
            for (int a = 0; a < 20; a++) {
                var sa = stored.scoreFunctionFor(a); var sb = recomputed.scoreFunctionFor(a);
                for (int b = 0; b < n; b += 7) assertEquals("symmetric " + a + " vs " + b, sb.similarityTo(b), sa.similarityTo(b), 1e-5f);
            }
        }
    }
}
