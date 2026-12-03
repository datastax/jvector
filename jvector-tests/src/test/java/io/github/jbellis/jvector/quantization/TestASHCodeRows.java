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
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * ASH codes as rows: a row holds what {@link AsymmetricHashing.QuantizedVector#write} writes, plus the centered offset;
 * a {@link ASHCodeRows.Run} over rows scores like the {@link ASHVectors} the model encodes directly, and symmetrically
 * through {@link ASHSymmetricScorer}; packed for the block kernel, the rows stand for queries against a rotated vector.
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

            // rows from the block encoder, the pre-encode's path: the serialized code then the centered offset
            int rowBytes = ASHCodeRows.rowBytes(ash);
            var compressor = ASHCodeRows.compressor(ash);
            assertEquals(rowBytes, compressor.compressedVectorSize());
            VectorFloat<?>[] block = vectors.toArray(new VectorFloat<?>[0]);
            ByteSequence<?>[] blockRows = new ByteSequence<?>[n];
            for (int i = 0; i < n; i++) blockRows[i] = vts.createByteSequence(rowBytes);
            compressor.encodeTo(block, n, blockRows);
            byte[] rows = new byte[n * rowBytes];
            var run = new ASHCodeRows.Run(ash, n);
            for (int i = 0; i < n; i++) {
                for (int b = 0; b < rowBytes; b++) rows[i * rowBytes + b] = blockRows[i].get(b);
                run.add(rows, i * rowBytes);
            }
            assertEquals(n, run.size());
            // One vector at a time writes the model's own serialization (byte-identical to QuantizedVector.write) with the
            // code's centered offset, and agrees with the block's row to the two projection kernels' summation orders: a
            // coordinate on a quantization boundary may take the other level (rare: a float ulp against a level's width),
            // which moves the scale with it; otherwise the headers agree to a half-precision ulp.
            int flippedFields = 0;
            var single = AsymmetricHashing.QuantizedVector.createEmpty(ash.quantizedDim, bits);
            var batched = AsymmetricHashing.QuantizedVector.createEmpty(ash.quantizedDim, bits);
            byte[] singleRow = new byte[rowBytes];
            for (int i = 0; i < n; i++) {
                var row = vts.createByteSequence(rowBytes);
                compressor.encodeTo(vectors.get(i), row);
                for (int b = 0; b < rowBytes; b++) singleRow[b] = row.get(b);
                var code = ash.encode(vectors.get(i));
                var out = ByteBufferIndexWriter.create(rowBytes - Float.BYTES, false);
                code.write(out, ash.quantizedDim, ash.bitsPerDimension);
                byte[] expected = java.util.Arrays.copyOf(out.getBuffer().array(), rowBytes - Float.BYTES);
                assertArrayEquals("row " + i + " at " + bits + " bits", expected, java.util.Arrays.copyOf(singleRow, rowBytes - Float.BYTES));
                assertEquals(ash.centeredOffset(code), ASHCodeRows.centeredOffset(ash, singleRow, 0), 0f);
                ASHCodeRows.read(ash, singleRow, 0, single);
                ASHCodeRows.read(ash, rows, i * rowBytes, batched);
                int flipped = 0;
                for (int d = 0; d < ash.quantizedDim; d++) {
                    if (AsymmetricHashing.projectionComponent(single.extraBits, 0, d, bits) != AsymmetricHashing.projectionComponent(batched.extraBits, 0, d, bits)) flipped++;
                }
                flippedFields += flipped;
                assertEquals("block row " + i + " landmark", single.landmark, batched.landmark);
                if (flipped == 0) {
                    assertEquals("block row " + i + " scale", single.scale, batched.scale, 2e-3f * Math.abs(single.scale));
                    assertEquals("block row " + i + " offset", single.offset, batched.offset, 2e-3f * Math.abs(single.offset) + 1e-3f);
                    assertEquals("block row " + i + " centered offset", ASHCodeRows.centeredOffset(ash, singleRow, 0), ASHCodeRows.centeredOffset(ash, rows, i * rowBytes),
                                 2e-3f * Math.abs(ASHCodeRows.centeredOffset(ash, singleRow, 0)) + 1e-3f);
                }
            }
            assertTrue("block rows: " + flippedFields + " of " + (n * ash.quantizedDim) + " fields differ from one vector at a time", flippedFields <= n * ash.quantizedDim / 1000);

            // The rows carry fp16 headers, as the model's own serialization does, so the run's vectors score like the
            // model's own in-memory encoding (the same batched path) to the header rounding.
            ASHVectors fromRows = run.vectors();
            for (int q = 0; q < 5; q++) {
                var reference = fromRows.scoreFunctionFor(vectors.get(q), VectorSimilarityFunction.DOT_PRODUCT);
                var inMemory = direct.scoreFunctionFor(vectors.get(q), VectorSimilarityFunction.DOT_PRODUCT);
                for (int i = 0; i < n; i++) {
                    assertEquals("row vs in-memory " + q + " vs " + i, inMemory.similarityTo(i), reference.similarityTo(i), 0.02f * Math.abs(inMemory.similarityTo(i)) + 1e-3f);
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

    /**
     * The roles swapped: the rows' codes as queries against exact vectors. The block kernel over one vector's table
     * gives each row the dot product of its decoded vector with the exact vector, equal to the per-code kernel's
     * and close to the exact dot product (COSINE: of the normalized sides).
     */
    @Test
    public void codesAsQueriesScoreTheirDecodedVectors() throws Exception {
        for (var sim : new VectorSimilarityFunction[] {VectorSimilarityFunction.DOT_PRODUCT, VectorSimilarityFunction.COSINE}) {
            for (int bits : new int[] {2, 4}) {
                int dim = 64, n = 200, m = 40;
                List<VectorFloat<?>> vectors = new ArrayList<>();
                for (int i = 0; i < n; i++) {
                    var v = vts.createFloatVector(dim);
                    for (int d = 0; d < dim; d++) v.set(d, (float) randomGaussian());
                    if (sim == VectorSimilarityFunction.DOT_PRODUCT) VectorUtil.l2normalize(v);
                    vectors.add(v);
                }
                var ash = AsymmetricHashing.initialize(new ListRandomAccessVectorValues(vectors, dim), sim, AsymmetricHashing.ITQ,
                                                       AsymmetricHashing.HEADER_BITS + bits * dim, 1, bits, PhysicalCoreExecutor.pool());
                int rowBytes = ASHCodeRows.rowBytes(ash);
                var compressor = ASHCodeRows.compressor(ash);
                byte[] rows = new byte[n * rowBytes];
                var run = new ASHCodeRows.Run(ash, n);
                for (int i = 0; i < n; i++) {
                    var row = vts.createByteSequence(rowBytes);
                    compressor.encodeTo(vectors.get(i), row);
                    for (int b = 0; b < rowBytes; b++) rows[i * rowBytes + b] = row.get(b);
                    run.add(rows, i * rowBytes);
                }
                var packed = run.scorer();
                // the exact side: m of the vectors as rows of the rotated store, read back as little-endian floats
                var rotated = ASHCodeRows.rotatedVectors(ash);
                assertEquals(Float.BYTES * ash.quantizedDim, rotated.compressedVectorSize());
                VectorFloat<?>[] exact = vectors.subList(0, m).toArray(new VectorFloat<?>[0]);
                ByteSequence<?>[] stored = new ByteSequence<?>[m];
                for (int k = 0; k < m; k++) stored[k] = vts.createByteSequence(rotated.compressedVectorSize());
                rotated.encodeTo(exact, m, stored);
                float[][] projected = new float[m][ash.quantizedDim];
                VectorFloat<?>[] rot = new VectorFloat<?>[m];
                float[][] landmarkDots = new float[m][ash.landmarkCount];
                for (int k = 0; k < m; k++) {
                    for (int d = 0; d < ash.quantizedDim; d++) {
                        projected[k][d] = Float.intBitsToFloat((stored[k].get(4 * d) & 0xFF) | ((stored[k].get(4 * d + 1) & 0xFF) << 8)
                                                               | ((stored[k].get(4 * d + 2) & 0xFF) << 16) | ((stored[k].get(4 * d + 3) & 0xFF) << 24));
                    }
                    rot[k] = vts.createFloatVector(projected[k]);
                    ash.landmarkTermsOfProjected(rot[k], landmarkDots[k]);
                }
                // one vector at a time projects as the block does, to the summation order of the two kernels
                var single = rotated.encode(exact[1]);
                for (int d = 0; d < ash.quantizedDim; d++) {
                    float one = Float.intBitsToFloat((single.get(4 * d) & 0xFF) | ((single.get(4 * d + 1) & 0xFF) << 8)
                                                     | ((single.get(4 * d + 2) & 0xFF) << 16) | ((single.get(4 * d + 3) & 0xFF) << 24));
                    assertEquals("one at a time vs the block, dimension " + d, projected[1][d], one, 1e-5f * (1 + Math.abs(one)));
                }
                // the rotation keeps dot products (COSINE: of the normalized vectors)
                for (int k = 1; k < m; k++) {
                    double truth = VectorUtil.dotProduct(exact[0], exact[k]);
                    if (sim == VectorSimilarityFunction.COSINE) truth /= Math.sqrt(VectorUtil.dotProduct(exact[0], exact[0]) * VectorUtil.dotProduct(exact[k], exact[k]));
                    assertEquals("rotated dot " + k, truth, VectorUtil.dotProduct(rot[0], rot[k]), 1e-4);
                }
                // a rotated row prepared as a query scores the codes as the vector itself does
                var preparer = new ASHQueryPreparer(ash);
                var byVector = preparer.newState();
                var byRow = preparer.newState();
                preparer.prepare(exact[2], byVector);
                preparer.prepareProjected(rot[2], byRow);
                var fromRows = run.vectors();
                var sfVector = fromRows.scoreFunctionFor(byVector);
                var sfRow = fromRows.scoreFunctionFor(byRow);
                for (int i = 0; i < n; i++) {
                    assertEquals(sim + " " + bits + "-bit rotated query vs code " + i, sfVector.similarityTo(i), sfRow.similarityTo(i), 2e-3f * (1 + Math.abs(sfVector.similarityTo(i))));
                }
                float[] table = ASHCodeRows.newVectorTable(ash);
                float[] out = new float[n];
                var code = AsymmetricHashing.QuantizedVector.createEmpty(ash.quantizedDim, bits);
                double error = 0;
                for (int x = 0; x < m; x++) {
                    ASHCodeRows.buildVectorTable(ash, projected[x], table);
                    packed.scoreCodesAsQueries(table, landmarkDots[x], out);
                    for (int i = 0; i < n; i++) {
                        ASHCodeRows.read(ash, rows, i * rowBytes, code);
                        float perCode = landmarkDots[x][code.landmark & 255] + ash.decodedDotProjected(code, projected[x]);
                        assertEquals(sim + " " + bits + "-bit row " + i + " vs vector " + x, perCode, out[i], 1e-4f * (1 + Math.abs(perCode)));
                        float truth = sim == VectorSimilarityFunction.COSINE
                                ? (float) (VectorUtil.dotProduct(vectors.get(i), exact[x]) / Math.sqrt(VectorUtil.dotProduct(vectors.get(i), vectors.get(i)) * VectorUtil.dotProduct(exact[x], exact[x])))
                                : VectorUtil.dotProduct(vectors.get(i), exact[x]);
                        error += Math.abs(out[i] - truth);
                    }
                }
                double mean = error / ((double) m * n);
                assertTrue(sim + " " + bits + "-bit mean error " + mean, mean < (bits == 2 ? 0.12 : 0.04));
            }
        }
    }
}
