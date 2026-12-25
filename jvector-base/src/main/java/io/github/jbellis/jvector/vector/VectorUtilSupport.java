/*
 * All changes to the original code are Copyright DataStax, Inc.
 *
 * Please see the included license file for details.
 */

/*
 * Original license:
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.jbellis.jvector.vector;

import io.github.jbellis.jvector.quantization.ASHQueryProjection;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.nio.ByteOrder;
import java.util.List;

/**
 * Interface for implementations of VectorUtil support.
 */
public interface VectorUtilSupport {

  /** Effective ASH kernel tuning for benchmark diagnostics. */
  default String ashKernelDescription() { return "portable scalar ASH kernels"; }

  /** Query factories select the tuned entry point once, outside the scoring hot loop. */
  default boolean usesAshProjectionTuning() { return false; }

  /** Explicitly tuned projection kernel; the ordinary entry point retains its compact default loop. */
  default float ashProjectionDotTuned(float[] query, byte[] code, int dimensions, int bitsPerDimension) {
    return ashProjectionDotTuned(query, code, 0, dimensions, bitsPerDimension);
  }

  /** As {@link #ashProjectionDotTuned(float[], byte[], int, int)} for the code starting at {@code codeOffset}. */
  default float ashProjectionDotTuned(float[] query, byte[] code, int codeOffset, int dimensions, int bitsPerDimension) {
    return ashProjectionDot(query, code, codeOffset, dimensions, bitsPerDimension);
  }

  /** Whether ASH nibble lookup and accumulation are implemented with SIMD. */
  default boolean supportsAshLutScoring() { return false; }

  /** Exact integer lookup for encoded C=1 query pairs. LUT stride is 32 (two repeated 16-entry tables). */
    default void ashSymmetricLutScore(byte[] codes, int groups, int stride, int lane, int count,
                                      short[] lut, float[] out, int outOffset) {
        for (int i = 0; i < count; i++) {
            long sum = 0;
            for (int g = 0; g < groups; g++) {
                int nibble = (codes[(g / 2) * stride + lane + i] >>> (4 * (g % 2))) & 15;
                sum += lut[g * 32 + nibble];
            }
            out[outOffset + i] = sum * .25f;
        }
    }

  /** Packed-to-packed integer dot products for symmetric ASH. */
  default boolean supportsAshSymmetricScoring() { return false; }

  default float ashSymmetricDot(long[] aBits, byte[] aCodes, long[] bBits, byte[] bCodes,
                                int dimensions, int bits) {
    throw new UnsupportedOperationException("Symmetric ASH SIMD is unavailable on this backend");
  }

  /** Whether {@link #ashSymmetricDotAt} is implemented (2- to 9-bit codes at array offsets). */
  default boolean supportsAshSymmetricDotAt() { return false; }

  /**
   * Symmetric packed dot product of 2- to 9-bit codes stored at offsets inside larger arrays. For 2 and 4 bits, the
   * same result as {@link #ashSymmetricDot} on the corresponding standalone code arrays; offset-binary codes (3 and 5
   * to 9 bits) give the exact sum of their decoded products.
   */
  default float ashSymmetricDotAt(byte[] aCodes, int aOffset, byte[] bCodes, int bOffset,
                                  int dimensions, int bits) {
    throw new UnsupportedOperationException("Offset symmetric ASH SIMD is unavailable on this backend");
  }

  /** Whether {@link #ashSymmetricDotRows} scores all rows in one call rather than one call per row. */
  default boolean supportsAshSymmetricDotRows() { return false; }

  /**
   * Symmetric dot products of one code against {@code count} codes stored {@code stride} bytes apart from
   * the start of {@code rows}: {@code out[i]} equals {@link #ashSymmetricDotAt} of the query and row {@code i}.
   * Requires {@link #supportsAshSymmetricDotAt()}.
   */
  default void ashSymmetricDotRows(byte[] query, int queryOffset, byte[] rows, int stride, int count,
                                   int dimensions, int bits, float[] out) {
    for (int i = 0; i < count; i++) out[i] = ashSymmetricDotAt(query, queryOffset, rows, i * stride, dimensions, bits);
  }

  /**
   * Symmetric 1-bit dot product, {@code dimensions - 2 * mismatches}, of sign words stored at offsets
   * inside larger arrays. Same result as {@link #ashSymmetricDot} with {@code bits == 1}.
   * Available whenever {@link #supportsAshSymmetricScoring()} is.
   */
  default float ashSymmetricBinaryDotAt(long[] aBits, int aOffset, long[] bBits, int bOffset, int dimensions) {
    throw new UnsupportedOperationException("Symmetric ASH SIMD is unavailable on this backend");
  }

  /** Whether canonical 2/4-bit projection codes have a single-vector SIMD kernel. */
  default boolean supportsAshProjectionScoring() { return false; }

  /** Whether canonical ASH codes can use an already prepared nibble LUT in SIMD. */
  default boolean supportsAshCanonicalLutScoring() { return false; }

  /** Whether canonical LUT scoring is implemented by the native backend. */
  default boolean supportsNativeAshCanonicalLutScoring() { return false; }

  /** Whether {@link #ashProjectionDot} has a native 2-bit kernel that decodes codes in registers. */
  default boolean supportsNativeAshTwoBitProjectionDot() { return false; }

  /** Fail before scoring when the caller explicitly requires a native ASH single scorer. */
  default void requireNativeAshSingleScoring(int bitsPerDimension) {
    throw new IllegalStateException("Native ASH single scoring is unavailable for b=" + bitsPerDimension);
  }

  /** Projection dot only; callers apply the vector's scale, offset and landmark term. */
  default float ashCanonicalLutDot(byte[] code, int groups, float[] lut) {
    return ashCanonicalLutDot(code, 0, groups, lut);
  }

  /** As {@link #ashCanonicalLutDot(byte[], int, float[])} for the code starting at {@code codeOffset}. */
  default float ashCanonicalLutDot(byte[] code, int codeOffset, int groups, float[] lut) {
    return ASHLutScoring.dotCanonical(code, codeOffset, groups, lut);
  }

  /** Whether {@link #ashOffsetBinaryDot} has a SIMD kernel that decodes fields directly, without a query LUT. */
  default boolean supportsAshOffsetBinaryDot() { return false; }

  /**
   * Dot product of a projected query with an offset-binary code (3 and 5 to 9 bits): dimension {@code j} is the
   * unsigned {@code bits}-bit field at bits {@code [j*bits, (j+1)*bits)} of the little-endian code starting at
   * {@code codeOffset}, with value {@code field - (2^bits - 1) / 2}. Its sum order is fixed, so a code scores the
   * same before and after the JIT compiles the kernel. Requires {@link #supportsAshOffsetBinaryDot()}.
   */
  default float ashOffsetBinaryDot(float[] query, byte[] code, int codeOffset, int dimensions, int bits) {
    throw new UnsupportedOperationException("Offset-binary ASH SIMD is unavailable on this backend");
  }

  /** Whether {@link #ashOffsetBinaryInt8Dot} has a SIMD kernel. */
  default boolean supportsAshOffsetBinaryInt8Dot() { return false; }

  /**
   * Exact integer dot product of an INT8 query with one lane of a FusedASH field-block neighborhood (3 and 5 to 9
   * bits): unit {@code u} holds 8 unsigned {@code bits}-bit fields in {@code bits} bytes at
   * {@code offset + u * unitStride}, and {@code digits[u * 8 + k]} (an INT8 value) multiplies field {@code k}. Requires
   * {@link #supportsAshOffsetBinaryInt8Dot()}.
   */
  default long ashOffsetBinaryInt8Dot(byte[] codes, int offset, int unitStride, int units, int bits, int[] digits) {
    throw new UnsupportedOperationException("Offset-binary INT8 ASH SIMD is unavailable on this backend");
  }

  /** Dot product of a projected query with a canonical signed-magnitude 2/4-bit code. */
  default float ashProjectionDot(float[] query, byte[] code, int dimensions, int bitsPerDimension) {
    return ashProjectionDot(query, code, 0, dimensions, bitsPerDimension);
  }

  /**
   * A 2- or 4-bit projected query rearranged for {@link #ashProjectionDotPrepared}, prepared once per query; null
   * when this backend scores with {@link #ashProjectionDot} instead.
   */
  default float[] ashPrepareProjectionQuery(float[] query, int dimensions, int bitsPerDimension) { return null; }

  /** {@link #ashProjectionDot} with a query from {@link #ashPrepareProjectionQuery}. */
  default float ashProjectionDotPrepared(float[] prepared, byte[] code, int codeOffset, int dimensions,
                                         int bitsPerDimension) {
    throw new UnsupportedOperationException("Prepared ASH projection scoring is unavailable on this backend");
  }

  /** As {@link #ashProjectionDot(float[], byte[], int, int)} for the code starting at {@code codeOffset}. */
  default float ashProjectionDot(float[] query, byte[] code, int codeOffset, int dimensions, int bitsPerDimension) {
    if (bitsPerDimension != 2 && bitsPerDimension != 4) {
      throw new IllegalArgumentException("Projection scoring requires 2 or 4 bits per dimension");
    }
    java.util.Objects.checkFromIndexSize(0, dimensions, query.length);
    int perByte = 8 / bitsPerDimension;
    java.util.Objects.checkFromIndexSize(codeOffset, dimensions / perByte + (dimensions % perByte == 0 ? 0 : 1), code.length);
    int sign = 1 << (bitsPerDimension - 1);
    float sum = 0;
    for (int i = 0; i < dimensions; i++) {
      int field = (code[codeOffset + i / perByte] & 255) >>> ((i % perByte) * bitsPerDimension);
      float magnitude = (field & (sign - 1)) + 0.5f;
      sum += query[i] * ((field & sign) == 0 ? -magnitude : magnitude);
    }
    return sum;
  }

  /**
   * Scores contiguous lanes in a byte-interleaved ASH block using a 16-entry LUT per nibble.
   * Even groups occupy low nibbles; odd groups occupy high nibbles. Each byte row has
   * {@code stride} lanes. Writes projection dot products, without per-vector headers.
   */
  default void ashLutScore(byte[] codes, int offset, int groups, int stride,
                           int lane, int count, float[] lut, float[] out, int outOffset) {
    ASHLutScoring.score(codes, offset, groups, stride, lane, count, lut, out, outOffset);
  }

  /**
   * Whether this provider implements complete FusedASH neighborhood scoring for one landmark.
   * Query factories use this capability independently of the standalone LUT primitive.
   *
   * @return {@code true} when {@link #ashScoreNeighborhood} is implemented
   */
  default boolean supportsAshNeighborhoodScoring() { return false; }

  /**
   * Scores one complete C=1 FusedASH neighborhood, including all serialized blocks and headers.
   * The result is {@code (1 + rawDotProduct) / 2}, unclamped, matching graph DOT_PRODUCT similarity.
   *
   * <p>Inputs are read-only for the call; output storage must be distinct from {@code lut}.
   * Calls may share immutable inputs across threads when their output arrays are separate.
   * On failure, output contents are unspecified. Implementations validate sizes before native access.</p>
   *
   * @param codes complete packed neighborhood, with full serialized storage for its final block
   * @param groups positive nibble group count, including a possible partial final group
   * @param blockSize serialized block width: 8, 16, or 32
   * @param capacity positive number of lanes to score, including graph padding
   * @param lut query LUT with at least {@code 16 * groups} floats
   * @param landmarkDot query dot product with the single landmark
   * @param out receives {@code capacity} similarities; later elements are left unchanged
   * @throws UnsupportedOperationException if this provider has no implementation
   * @throws IllegalArgumentException for an invalid shape or aliased LUT/output
   * @throws IndexOutOfBoundsException if an array is too small
   * @throws IllegalStateException if a scored lane contains a nonzero landmark ID
   */
  default void ashScoreNeighborhood(byte[] codes, int groups, int blockSize, int capacity,
                                    float[] lut, float landmarkDot, float[] out) {
    throw new UnsupportedOperationException("Native ASH neighborhood scoring is unavailable");
  }

  /** Whether {@link #ashScoreNeighborhoodInt8} is implemented. */
  default boolean supportsAshInt8NeighborhoodScoring() { return false; }

  /**
   * Scores one complete C=1 FusedASH neighborhood of offset-binary codes (3 and 5 to 9 bits) with an
   * INT8 query. Each block's body is {@code [unit][lane][bits bytes]} for {@code units} units of
   * eight dimensions, followed by the usual headers. Per lane,
   * {@code dot = (<q, field> - center) * invScale}, and the result is
   * {@code (1 + scale * dot + landmarkDot + offset) / 2}, unclamped.
   *
   * @param codes complete packed neighborhood, with full serialized storage for its final block
   * @param bits bits per dimension: 3, 5, 6, 7, 8 or 9
   * @param units positive number of eight-dimension units
   * @param blockSize serialized block width: 8, 16, or 32
   * @param capacity positive number of lanes to score, including graph padding
   * @param q INT8 query, {@code units * 8} entries
   * @param invScale reciprocal of the query quantization scale
   * @param center {@code (2^bits - 1)/2 * sum(q)}
   * @param landmarkDot query dot product with the single landmark
   * @param out receives {@code capacity} similarities; later elements are left unchanged
   * @throws UnsupportedOperationException if this provider has no implementation
   * @throws IllegalArgumentException for an invalid shape
   * @throws IndexOutOfBoundsException if an array is too small
   * @throws IllegalStateException if a scored lane contains a nonzero landmark ID
   */
  default void ashScoreNeighborhoodInt8(byte[] codes, int bits, int units, int blockSize, int capacity,
                                        byte[] q, float invScale, float center, float landmarkDot, float[] out) {
    throw new UnsupportedOperationException("Native INT8 ASH neighborhood scoring is unavailable");
  }

  /**
   * Whether each neighborhood kernel this provider supports also has a EUCLIDEAN form:
   * {@link #ashScoreNeighborhoodEuclidean} and, where INT8 neighborhoods are supported,
   * {@link #ashScoreNeighborhoodInt8Euclidean}.
   */
  default boolean supportsAshEuclideanNeighborhoodScoring() { return false; }

  /**
   * {@link #ashScoreNeighborhood} for a EUCLIDEAN model: with {@code e} the per-lane estimate
   * {@code scale * <lut, code> + landmarkDot + offset}, each output is
   * {@code 1 / (1 + max(0, squaredDistancePerEstimate * e))}.
   *
   * @param squaredDistancePerEstimate the model's factor from estimate to squared distance; negative
   * @throws UnsupportedOperationException if this provider has no implementation
   */
  default void ashScoreNeighborhoodEuclidean(byte[] codes, int groups, int blockSize, int capacity, float[] lut,
                                             float landmarkDot, float squaredDistancePerEstimate, float[] out) {
    throw new UnsupportedOperationException("Native EUCLIDEAN ASH neighborhood scoring is unavailable");
  }

  /**
   * {@link #ashScoreNeighborhoodInt8} for a EUCLIDEAN model, with the output of
   * {@link #ashScoreNeighborhoodEuclidean}.
   *
   * @throws UnsupportedOperationException if this provider has no implementation
   */
  default void ashScoreNeighborhoodInt8Euclidean(byte[] codes, int bits, int units, int blockSize, int capacity,
                                                 byte[] q, float invScale, float center, float landmarkDot,
                                                 float squaredDistancePerEstimate, float[] out) {
    throw new UnsupportedOperationException("Native EUCLIDEAN INT8 ASH neighborhood scoring is unavailable");
  }

  /** Calculates the dot product of the given float arrays. */
  float dotProduct(VectorFloat<?> a, VectorFloat<?> b);

  /** Calculates the dot product of float arrays of differing sizes, or a subset of the data */
  float dotProduct(VectorFloat<?> a, int aoffset, VectorFloat<?> b, int boffset, int length);

  /** Returns the cosine similarity between the two vectors. */
  float cosine(VectorFloat<?> v1, VectorFloat<?> v2);

  /** Calculates the cosine similarity of VectorFloats of differing sizes, or a subset of the data */
  float cosine(VectorFloat<?> a, int aoffset, VectorFloat<?> b, int boffset, int length);

  /** Returns the sum of squared differences of the two vectors. */
  float squareDistance(VectorFloat<?> a, VectorFloat<?> b);

  /** Calculates the sum of squared differences of float arrays of differing sizes, or a subset of the data */
  float squareDistance(VectorFloat<?> a, int aoffset, VectorFloat<?> b, int boffset, int length);

  /**
   * Computes {@code dotProduct(q, targets[i])} into {@code results[i]} for each {@code i < count}. Implementations may
   * score several targets in one pass, which overlaps their memory loads; each result must equal the one the
   * two-argument method returns for the same pair. All vectors must have the length of {@code q}.
   */
  default void dotProduct(VectorFloat<?> q, VectorFloat<?>[] targets, int count, float[] results) {
    for (int i = 0; i < count; i++) {
      results[i] = dotProduct(q, targets[i]);
    }
  }

  /** The bulk form of {@link #cosine(VectorFloat, VectorFloat)}, with the contract of the bulk dotProduct. */
  default void cosine(VectorFloat<?> q, VectorFloat<?>[] targets, int count, float[] results) {
    for (int i = 0; i < count; i++) {
      results[i] = cosine(q, targets[i]);
    }
  }

  /** The bulk form of {@link #squareDistance(VectorFloat, VectorFloat)}, with the contract of the bulk dotProduct. */
  default void squareDistance(VectorFloat<?> q, VectorFloat<?>[] targets, int count, float[] results) {
    for (int i = 0; i < count; i++) {
      results[i] = squareDistance(q, targets[i]);
    }
  }

  /**
   * Optionally finds the closest contiguous centroid in one bulk operation.
   * Returns {@code -1} when unsupported so callers can retain their Java loop
   * in its original compilation context. Supported implementations retain the
   * first centroid on equal distances and must validate the supplied regions.
   */
  default int tryClosestCentroid(VectorFloat<?> point, int pointOffset,
                                VectorFloat<?> centroids, int centroidCount, int dimension) {
    return -1;
  }

  /**
   * Optionally writes {@code source * multiplier} directly into a destination region.
   * Returns false without modifying the destination when unsupported. The source
   * and destination regions must not overlap.
   */
  default boolean tryScaleTo(VectorFloat<?> source, VectorFloat<?> destination,
                             int destinationOffset, float multiplier) {
    return false;
  }

  /**
   * Optionally subtracts a point from its old cluster sum, then adds it to its new
   * cluster sum in one call. All three vectors must have equal lengths and disjoint
   * storage. Returns false without modifying the sums when unsupported.
   */
  default boolean trySubtractAddInPlace(VectorFloat<?> oldSum, VectorFloat<?> newSum,
                                       VectorFloat<?> point) {
    return false;
  }

  /**
   * Optionally computes squared distances to one KMeans++ centroid into existing
   * scratch, then updates the existing componentwise minima. Points must have the
   * centroid's dimension; all arrays must be disjoint. Returns false without
   * modifying either output when unsupported. The caller retains its original
   * distance/minimum loops for other providers and dimensions.
   */
  default boolean tryUpdateKMeansDistances(VectorFloat<?>[] points, VectorFloat<?> centroid,
                                           VectorFloat<?> minima, VectorFloat<?> scratch) {
    return false;
  }

  /**
   * Optionally writes, for each of {@code count} points stored one dimension per row in {@code block}
   * (coordinate j of point i at {@code j * count + i}), the index of its closest contiguous centroid by squared L2
   * distance into {@code nearest[i]}. Equal distances keep the first centroid. Implementations validate the regions.
   * Returns false without writing when unsupported.
   */
  default boolean tryClosestCentroids(VectorFloat<?> block, int count, int dimension,
                                      VectorFloat<?> centroids, int centroidCount, int[] nearest) {
    return false;
  }

  /**
   * As {@link #tryClosestCentroids}, by the anisotropic loss of unit-length points: for point x and centroid c,
   * {@code pcm * p * p + (|c|^2 - 2 c.x + |x|^2 - p * p)} with {@code p = c.x - |x|^2}. {@code pointNormsSquared[i]}
   * holds |x|^2 for point i and {@code centroidNormsSquared[c]} holds |c|^2. Returns false without writing when
   * unsupported.
   */
  default boolean tryClosestCentroidsAnisotropic(VectorFloat<?> block, int count, int dimension, VectorFloat<?> pointNormsSquared,
                                                 VectorFloat<?> centroids, VectorFloat<?> centroidNormsSquared,
                                                 int centroidCount, float parallelCostMultiplier, int[] nearest) {
    return false;
  }

  /**
   * Optionally lowers {@code minima[minimaOffset + i]} to the squared L2 distance from point i of {@code block}
   * (stored as for {@link #tryClosestCentroids}) to the centroid at {@code centroidOffset}, for the k-means++
   * seeding, and returns the sum of those {@code count} minima. Implementations validate the regions.
   * Returns a negative value without writing when unsupported.
   */
  default float tryUpdateMinima(VectorFloat<?> block, int count, int dimension,
                                VectorFloat<?> centroids, int centroidOffset, VectorFloat<?> minima, int minimaOffset) {
    return -1;
  }

  /** returns the sum of the given vectors. */
  VectorFloat<?> sum(List<VectorFloat<?>> vectors);

  /** return the sum of the components of the vector */
  float sum(VectorFloat<?> vector);

  /** Multiply vector by multiplier, in place (vector will be modified) */
  void scale(VectorFloat<?> vector, float multiplier);

  /** Adds v2 into v1, in place (v1 will be modified) */
  void addInPlace(VectorFloat<?> v1, VectorFloat<?> v2);

  /** Adds value to each element of v1, in place (v1 will be modified) */
  void addInPlace(VectorFloat<?> v1, float value);

  /** Subtracts v2 from v1, in place (v1 will be modified) */
  void subInPlace(VectorFloat<?> v1, VectorFloat<?> v2);

  /** Subtracts value from each element of v1, in place (v1 will be modified) */
  void subInPlace(VectorFloat<?> vector, float value);

  /** @return a - b, element-wise */
  VectorFloat<?> sub(VectorFloat<?> a, VectorFloat<?> b);

  /** Subtracts value from each element of a */
  VectorFloat<?> sub(VectorFloat<?> a, float value);

  /** @return a - b, element-wise, starting at aOffset and bOffset respectively */
  VectorFloat<?> sub(VectorFloat<?> a, int aOffset, VectorFloat<?> b, int bOffset, int length);

  /** Calculates the minimum value for every corresponding lane values in v1 and v2, in place (v1 will be modified) */
  void minInPlace(VectorFloat<?> v1, VectorFloat<?> v2);

  /**
   * Calculates the sum of sparse points in a vector.
   * <p>
   * This assumes the data vector is a 2d matrix which has been flattened into 1 dimension
   * so rather than data[n][m] it's data[n * m].  With this layout this method can quickly
   * assemble the data from this heap and sum it.
   *
   * @param data the vector of all datapoints
   * @param baseIndex the start of the data in the offset table
   *                  (scaled by the index of the lookup table)
   * @param baseOffsets bytes that represent offsets from the baseIndex
   * @return the sum of the points
   */
  float assembleAndSum(VectorFloat<?> data, int baseIndex, ByteSequence<?> baseOffsets);

  /**
   * Calculates the sum of sparse points in a vector.
   *
   * @param data the vector of all datapoints
   * @param baseIndex the start of the data in the offset table
   *                  (scaled by the index of the lookup table)
   * @param baseOffsets bytes that represent offsets from the baseIndex
   * @param baseOffsetsOffset the offset into the baseOffsets ByteSequence
   * @param baseOffsetsLength the length of the baseOffsets ByteSequence to use
   * @return the sum of the points
   */
  float assembleAndSum(VectorFloat<?> data, int baseIndex, ByteSequence<?> baseOffsets, int baseOffsetsOffset, int baseOffsetsLength);

  /** The calling thread's gather scratch for the overloads that take one, or null when this provider needs none. */
  default int[] gatherScratch() {
    return null;
  }

  /** The length of a gather scratch for the overloads that take one, or 0 when this provider needs none. */
  default int gatherScratchLength() {
    return 0;
  }

  /**
   * As {@link #assembleAndSum(VectorFloat, int, ByteSequence, int, int)}, gathering through {@code scratch}
   * ({@link #gatherScratch}, used on the thread it came from).
   */
  default float assembleAndSum(VectorFloat<?> data, int baseIndex, ByteSequence<?> baseOffsets, int baseOffsetsOffset,
                               int baseOffsetsLength, int[] scratch) {
    return assembleAndSum(data, baseIndex, baseOffsets, baseOffsetsOffset, baseOffsetsLength);
  }

  /**
   * The centroid slot width, in floats, for the codebook layout {@link #pqCodePairSimilarity} reads, given the
   * narrowest and widest subspace; 0 keeps each subspace's own width. A nonzero stride is at least {@code maxWidth}.
   */
  default int pqCodePairStride(int minWidth, int maxWidth) {
    return 0;
  }

  /**
   * Whether a centroid-pair table ({@link #assembleAndSumPQ}) scores PQ code pairs faster than
   * {@link #pqCodePairSimilarity} when the narrowest subspace is {@code minWidth} floats.
   */
  default boolean pqCodePairUsesTable(int minWidth) {
    return false;
  }

  /**
   * Whether {@link #pqDecode} and {@link #pqDecodeAndCompare} handle PQ codebooks whose subspaces are all
   * {@code width} floats, laid out back to back: subspace m's centroid c starts at
   * {@code clusterCount * width * m + width * c}.
   */
  default boolean pqDecodeSupported(int width) {
    return false;
  }

  /**
   * Scratch for {@link #pqDecode}: room for {@code floats} floats, in whatever form this provider decodes into
   * fastest (the native provider uses aligned off-heap memory). Requires {@link #pqDecodeSupported}.
   */
  default Object pqDecodeScratch(int floats) {
    throw new UnsupportedOperationException("PQ decoding is not supported by " + getClass().getSimpleName());
  }

  /**
   * Writes the vector a PQ code encodes (relative to the model's global centroid, if any) into {@code scratch} from
   * float {@code offset}, and returns its squared norm. The codebooks are laid out as {@link #pqDecodeSupported}
   * describes.
   */
  default float pqDecode(VectorFloat<?> codebooks, int clusterCount, int width, int subspaces,
                         ByteSequence<?> code, int codeOffset, Object scratch, int offset) {
    throw new UnsupportedOperationException("PQ decoding is not supported by " + getClass().getSimpleName());
  }

  /**
   * As {@link #pqDecode}, also comparing the decoded vector with the one already in {@code scratch} at
   * {@code otherOffset}. Returns their dot product; {@code result[0]} receives the decoded vector's squared norm and
   * {@code result[1]} the squared distance between the two. One pass serves every similarity: it is bound by the
   * codebook reads, so the extra arithmetic costs little.
   */
  default float pqDecodeAndCompare(VectorFloat<?> codebooks, int clusterCount, int width, int subspaces,
                                   ByteSequence<?> code, int codeOffset, Object scratch, int offset,
                                   int otherOffset, float[] result) {
    throw new UnsupportedOperationException("PQ decoding is not supported by " + getClass().getSimpleName());
  }

  /**
   * The dot product of two decoded vectors in {@link #pqDecodeScratch} scratch; {@code length} is a multiple of 64
   * floats (rows are padded with zeros to one).
   */
  default float pqScratchDot(Object scratch, int offset1, int offset2, int length) {
    throw new UnsupportedOperationException("PQ decoding is not supported by " + getClass().getSimpleName());
  }

  /** Sets {@code length} floats of {@link #pqDecodeScratch} scratch, from {@code offset}, to zero. */
  default void pqScratchClear(Object scratch, int offset, int length) {
    throw new UnsupportedOperationException("PQ decoding is not supported by " + getClass().getSimpleName());
  }

  /**
   * The squared distance between two decoded vectors in {@link #pqDecodeScratch} scratch; {@code length} is a
   * multiple of 64 floats (rows are padded with zeros to one).
   */
  default float pqScratchSquareDistance(Object scratch, int offset1, int offset2, int length) {
    throw new UnsupportedOperationException("PQ decoding is not supported by " + getClass().getSimpleName());
  }

  /**
   * Scores the vectors two PQ codes encode against each other, reading centroids straight from codebooks
   * laid out back to back (subspace m's centroids start at {@code clusterCount * subspaceOffsets[m]}).
   * Returns the dot product when {@code dot} is true, else the squared distance. {@code dimBase[j]} is
   * dimension j's index in centroid 0 of its subspace; {@code minWidth} and {@code maxWidth} bound the
   * subspace widths.
   */
  default float pqCodePairSimilarity(boolean dot, VectorFloat<?> codebooks, int clusterCount,
                                     int[] subspaceOffsets, int[] subspaceWidths, int minWidth, int maxWidth, int[] dimBase,
                                     ByteSequence<?> code1, int offset1, ByteSequence<?> code2, int offset2) {
    float sum = 0;
    for (int m = 0; m < subspaceOffsets.length; m++) {
      int width = subspaceWidths[m], base = clusterCount * subspaceOffsets[m];
      int b1 = base + Byte.toUnsignedInt(code1.get(offset1 + m)) * width;
      int b2 = base + Byte.toUnsignedInt(code2.get(offset2 + m)) * width;
      for (int t = 0; t < width; t++) {
        float x = codebooks.get(b1 + t), y = codebooks.get(b2 + t);
        sum += dot ? x * y : (x - y) * (x - y);
      }
    }
    return sum;
  }

  /**
   * Calculates the distance between 2 vectors, which were quantized using Product Quantization, using a precomputed table of partial results
   *
   * See {@link ProductQuantization#createCodebookPartialSums(VectorSimilarityFunction)}
   *
   * @param codebookPartialSums the vector of all PQ
   * @param subspaceCount the number of PQ subspaces
   * @param vector1Ordinals Specifies which centroid vector is used for each of node1's subvectors
   * @param vector1OrdinalOffset the offset into the vector1Ordinals ByteSequence for node1 (in case vector1Ordinals is a chunk of many nodes)
   * @param node2Ordinals Specifies which centroid vector is used for each of node2's subvectors
   * @param node2OrdinalOffset the offset into the vector1Ordinals ByteSequence for node2 (in case vector1Ordinals is a chunk of many nodes)
   * @param clusterCount the number of PQ clusters per subvector in the codebook
   * @return the sum of the vectors
   */
  float assembleAndSumPQ(VectorFloat<?> codebookPartialSums, int subspaceCount, ByteSequence<?> vector1Ordinals, int vector1OrdinalOffset, ByteSequence<?> node2Ordinals, int node2OrdinalOffset, int clusterCount);

  /**
   * The dot product of the signed int8 values {@code a[aOffset, aOffset + length)} and
   * {@code b[bOffset, bOffset + length)}: exact while its magnitude is at most 2^24, and within float rounding beyond
   * (the native kernel returns a float). {@link #int8DotProducts} is always exact.
   */
  default int int8DotProduct(byte[] a, int aOffset, byte[] b, int bOffset, int length) {
    java.util.Objects.checkFromIndexSize(aOffset, length, a.length);
    java.util.Objects.checkFromIndexSize(bOffset, length, b.length);
    int sum = 0;
    for (int i = 0; i < length; i++) {
      sum += a[aOffset + i] * b[bOffset + i];
    }
    return sum;
  }

  /**
   * The exact dot products of the signed int8 query {@code query[queryOffset, queryOffset + length)} with
   * {@code count} rows of {@code length} values, the first at {@code rows[0]} and each {@code stride} bytes after the
   * last: {@code out[i]} for row {@code i}. Scores a gathered batch of int8 vectors in one call.
   */
  default void int8DotProducts(byte[] query, int queryOffset, byte[] rows, int stride, int count, int length, int[] out) {
    checkInt8Rows(query, queryOffset, rows, stride, count, length, out);
    for (int r = 0; r < count; r++) {
      out[r] = int8DotProduct(query, queryOffset, rows, r * stride, length);
    }
  }

  /** The most rows {@link #nearestAffineInt8} compares in one call. */
  int NEAREST_AFFINE_INT8_ROWS = 64;

  /**
   * Compares several affine-int8 vectors with a block of others, and reports only those nearer than each one's bar.
   * The vectors are {@code vectorStride} bytes apart in {@code vectors} and {@code stride} in {@code rows}, which may be
   * the same array, as {@link io.github.jbellis.jvector.quantization.AffineInt8Quantization} makes them for EUCLIDEAN: their codes, then
   * four little-endian floats, scale, offset, scale times code sum, and squared length. A distance is the squared
   * Euclidean distance of the dequantized vectors.
   *
   * @param queries      the indexes in {@code vectors} of the {@code queryCount} vectors to compare
   * @param first        the first of the {@code count} rows, at most {@link #NEAREST_AFFINE_INT8_ROWS}, to compare them with
   * @param bars         per query, the distance a hit must be below
   * @param hitCounts    receives each query's number of hits
   * @param hitRows      receives query i's hits, as indexes in {@code rows} in ascending order, from {@code i * count}
   * @param hitDistances receives their distances, in the same places
   */
  default void nearestAffineInt8(byte[] vectors, int vectorStride, int[] queries, int queryCount, byte[] rows, int stride,
                                 int dimension, int first, int count, float[] bars, int[] hitCounts, int[] hitRows, float[] hitDistances) {
    checkNearestAffineInt8(vectors, vectorStride, queries, queryCount, rows, stride, dimension, first, count, bars, hitCounts, hitRows, hitDistances);
    var own = java.nio.ByteBuffer.wrap(vectors).order(java.nio.ByteOrder.LITTLE_ENDIAN);
    var terms = java.nio.ByteBuffer.wrap(rows).order(java.nio.ByteOrder.LITTLE_ENDIAN);
    for (int i = 0; i < queryCount; i++) {
      int q = queries[i] * vectorStride, at = q + dimension, hits = i * count;
      float t = own.getFloat(at), o = own.getFloat(at + 4), w = own.getFloat(at + 8), l = own.getFloat(at + 12);
      float base = dimension * o + w;
      for (int r = first; r < first + count; r++) {
        int row = r * stride, rt = row + dimension;
        float product = terms.getFloat(rt + 4) * base + o * terms.getFloat(rt + 8) + t * terms.getFloat(rt) * int8DotProduct(vectors, q, rows, row, dimension);
        float distance = Math.max(0f, l + terms.getFloat(rt + 12) - 2 * product);
        if (distance < bars[i]) {
          hitRows[hits] = r;
          hitDistances[hits++] = distance;
        }
      }
      hitCounts[i] = hits - i * count;
    }
  }

  /** Checks the arguments of {@link #nearestAffineInt8}. */
  static void checkNearestAffineInt8(byte[] vectors, int vectorStride, int[] queries, int queryCount, byte[] rows, int stride,
                                     int dimension, int first, int count, float[] bars, int[] hitCounts, int[] hitRows, float[] hitDistances) {
    int stored = rows.length / Math.max(1, stride), own = vectors.length / Math.max(1, vectorStride);
    boolean valid = dimension > 0 && Math.min(stride, vectorStride) >= dimension + 4 * Float.BYTES && count >= 0 && count <= NEAREST_AFFINE_INT8_ROWS
        && first >= 0 && first <= stored - count && queryCount >= 0 && queryCount <= queries.length && queryCount <= bars.length
        && queryCount <= hitCounts.length && (long) queryCount * count <= Math.min(hitRows.length, hitDistances.length);
    for (int i = 0; valid && i < queryCount; i++) valid = queries[i] >= 0 && queries[i] < own;
    if (!valid) throw new IndexOutOfBoundsException("affine int8 rows: " + queryCount + " queries of " + own + ", rows " + first + " to " + ((long) first + count) + " of " + stored);
  }

  /**
   * The squared distances of one affine-int8 vector to others scattered over four arrays; the vectors are stored as for
   * {@link #nearestAffineInt8}.
   *
   * @param arrays    four arrays, any of which may be empty
   * @param where     where the {@code count} others are: the offset in an array, times four, plus the array's number
   * @param next      where {@code nextCount} vectors are that a later call will need. An implementation may fetch them
   *                  into the cache meanwhile
   * @param distances receives the {@code count} distances
   */
  default void affineInt8Distances(byte[] query, int queryOffset, byte[][] arrays, long[] where, int count, int dimension,
                                   long[] next, int nextCount, float[] distances) {
    checkAffineInt8Distances(query, queryOffset, arrays, where, count, dimension, next, nextCount, distances);
    if (count == 0) return;
    // Java cannot prefetch. Reading a little of all the vectors first lets the processor wait for many at once.
    int touched = 0;
    for (int i = 0; i < count; i++) {
      byte[] array = arrays[(int) where[i] & 3];
      for (int at = (int) (where[i] >> 2), end = at + dimension; at < end; at += 64) touched += array[at];
    }
    distances[0] = touched; // so that the reads are not optimized away
    var own = java.nio.ByteBuffer.wrap(query).order(java.nio.ByteOrder.LITTLE_ENDIAN);
    int terms = queryOffset + dimension;
    float t = own.getFloat(terms), o = own.getFloat(terms + 4), l = own.getFloat(terms + 12), base = dimension * o + own.getFloat(terms + 8);
    var buffers = new java.nio.ByteBuffer[arrays.length];
    for (int a = 0; a < arrays.length; a++) buffers[a] = java.nio.ByteBuffer.wrap(arrays[a]).order(java.nio.ByteOrder.LITTLE_ENDIAN);
    for (int i = 0; i < count; i++) {
      int a = (int) where[i] & 3, at = (int) (where[i] >> 2), end = at + dimension;
      float product = buffers[a].getFloat(end + 4) * base + o * buffers[a].getFloat(end + 8)
          + t * buffers[a].getFloat(end) * int8DotProduct(query, queryOffset, arrays[a], at, dimension);
      distances[i] = Math.max(0f, l + buffers[a].getFloat(end + 12) - 2 * product);
    }
  }

  /** Checks the arguments of {@link #affineInt8Distances}, but not where the next vectors are, which are not read. */
  static void checkAffineInt8Distances(byte[] query, int queryOffset, byte[][] arrays, long[] where, int count, int dimension,
                                       long[] next, int nextCount, float[] distances) {
    int bytes = dimension + 4 * Float.BYTES;
    boolean valid = dimension > 0 && queryOffset >= 0 && queryOffset <= query.length - bytes && arrays.length == 4 && count >= 0
        && count <= Math.min(where.length, distances.length) && nextCount >= 0 && nextCount <= next.length;
    for (int i = 0; valid && i < count; i++) valid = where[i] >= 0 && where[i] >> 2 <= arrays[(int) where[i] & 3].length - bytes;
    if (!valid) throw new IndexOutOfBoundsException("affine int8 vectors: " + count + " of dimension " + dimension + ", then " + nextCount);
  }

  /** Checks the arguments of {@link #int8DotProducts}. */
  static void checkInt8Rows(byte[] query, int queryOffset, byte[] rows, int stride, int count, int length, int[] out) {
    java.util.Objects.checkFromIndexSize(queryOffset, length, query.length);
    if (count < 0 || stride < length || count > out.length
        || (count > 0 && (long) (count - 1) * stride + length > rows.length)) {
      throw new IndexOutOfBoundsException("int8 rows: count " + count + ", stride " + stride + ", length " + length
                                          + " in " + rows.length + " bytes, " + out.length + " outputs");
    }
  }

  /**
   * Calculates the dot product of two signed int8 byte vectors.
   * The default is a scalar fallback; implementations should override it with a faster version.
   */
  default float dotProduct(ByteSequence<?> a, ByteSequence<?> b) {
    int sum = 0;
    for (int i = 0; i < a.length(); i++) {
      sum += a.get(i) * b.get(i);
    }
    return sum;
  }

  /**
   * Returns the sum of squared differences of two signed int8 byte vectors.
   * The default is a scalar fallback; implementations should override it with a faster version.
   */
  default float squareDistance(ByteSequence<?> a, ByteSequence<?> b) {
    int sum = 0;
    for (int i = 0; i < a.length(); i++) {
      int diff = a.get(i) - b.get(i);
      sum += diff * diff;
    }
    return sum;
  }

  /**
   * Returns the cosine similarity of two signed int8 byte vectors.
   * The default is a scalar fallback; implementations should override it with a faster version.
   */
  default float cosine(ByteSequence<?> a, ByteSequence<?> b) {
    long dot = 0, normA = 0, normB = 0;
    for (int i = 0; i < a.length(); i++) {
      int ai = a.get(i), bi = b.get(i);
      dot += ai * bi;
      normA += ai * ai;
      normB += bi * bi;
    }
    return (float) (dot / Math.sqrt((double) normA * normB));
  }

  int hammingDistance(long[] v1, long[] v2);

  void calculatePartialSums(VectorFloat<?> codebook, int codebookIndex, int size, int clusterCount, VectorFloat<?> query, int offset, VectorSimilarityFunction vsf, VectorFloat<?> partialSums);

  /**
   * The whole query table from transposed codebooks: for subspace {@code m}, with {@code subspaceSizes[m]} dimensions
   * starting at {@code subspaceOffsets[m]}, and centroid {@code c}, {@code partialSums[m * clusterCount + c]} is the
   * dot product (DOT_PRODUCT) or squared distance (EUCLIDEAN) of the centroid and the query's slice. In
   * {@code transposed}, subspace {@code m} starts at {@code clusterCount * subspaceOffsets[m]}, and dimension
   * {@code t} of its centroid {@code c} is at {@code t * clusterCount + c} from there. The query is centered first:
   * dimension {@code i} is {@code query[i] - center[i]} (pass zeros for an uncentered query).
   */
  default void calculatePartialSumsTransposed(VectorFloat<?> transposed, int[] subspaceSizes, int[] subspaceOffsets,
                                              int clusterCount, VectorFloat<?> query, VectorFloat<?> center,
                                              VectorSimilarityFunction vsf, VectorFloat<?> partialSums) {
    boolean dot;
    switch (vsf) {
      case DOT_PRODUCT: dot = true; break;
      case EUCLIDEAN: dot = false; break;
      default: throw new UnsupportedOperationException("Unsupported similarity function " + vsf);
    }
    for (int m = 0; m < subspaceSizes.length; m++) {
      int size = subspaceSizes[m], offset = subspaceOffsets[m], base = clusterCount * offset;
      // eight centroids at a time, so each dimension's row is read in order; each sum still runs over t in order
      int c = 0;
      for (; c + 8 <= clusterCount; c += 8) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        for (int t = 0; t < size; t++) {
          float y = query.get(offset + t) - center.get(offset + t);
          int at = base + t * clusterCount + c;
          float x0 = transposed.get(at), x1 = transposed.get(at + 1), x2 = transposed.get(at + 2), x3 = transposed.get(at + 3);
          float x4 = transposed.get(at + 4), x5 = transposed.get(at + 5), x6 = transposed.get(at + 6), x7 = transposed.get(at + 7);
          if (dot) {
            s0 += x0 * y; s1 += x1 * y; s2 += x2 * y; s3 += x3 * y;
            s4 += x4 * y; s5 += x5 * y; s6 += x6 * y; s7 += x7 * y;
          } else {
            s0 += (x0 - y) * (x0 - y); s1 += (x1 - y) * (x1 - y); s2 += (x2 - y) * (x2 - y); s3 += (x3 - y) * (x3 - y);
            s4 += (x4 - y) * (x4 - y); s5 += (x5 - y) * (x5 - y); s6 += (x6 - y) * (x6 - y); s7 += (x7 - y) * (x7 - y);
          }
        }
        int to = m * clusterCount + c;
        partialSums.set(to, s0); partialSums.set(to + 1, s1); partialSums.set(to + 2, s2); partialSums.set(to + 3, s3);
        partialSums.set(to + 4, s4); partialSums.set(to + 5, s5); partialSums.set(to + 6, s6); partialSums.set(to + 7, s7);
      }
      for (; c < clusterCount; c++) {
        float sum = 0;
        for (int t = 0; t < size; t++) {
          float x = transposed.get(base + t * clusterCount + c), y = query.get(offset + t) - center.get(offset + t);
          sum += dot ? x * y : (x - y) * (x - y);
        }
        partialSums.set(m * clusterCount + c, sum);
      }
    }
  }

  /**
   * PQ-encodes one point from transposed codebooks, laid out as for {@link #calculatePartialSumsTransposed}: for each
   * subspace {@code m}, sets {@code codes[m]} to the centroid nearest by squared distance to the point's slice, which
   * is centered first ({@code point[i] - center[i]}; pass zeros for an uncentered point). Equal distances keep the
   * first centroid; at most 256 centroids. Returns the sum of the chosen squared distances, which is not finite when
   * the point is not.
   */
  default float closestCentroidsTransposed(VectorFloat<?> transposed, int[] subspaceSizes, int[] subspaceOffsets,
                                           int clusterCount, VectorFloat<?> point, VectorFloat<?> center,
                                           ByteSequence<?> codes) {
    float total = 0;
    for (int m = 0; m < subspaceSizes.length; m++) {
      int size = subspaceSizes[m], offset = subspaceOffsets[m], base = clusterCount * offset;
      float min = Float.POSITIVE_INFINITY;
      int nearest = 0;
      // eight centroids at a time, so each dimension's row is read in order; each sum still runs over t in order
      int c = 0;
      for (; c + 8 <= clusterCount; c += 8) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        for (int t = 0; t < size; t++) {
          float x = point.get(offset + t) - center.get(offset + t);
          int at = base + t * clusterCount + c;
          float d0 = transposed.get(at) - x, d1 = transposed.get(at + 1) - x;
          float d2 = transposed.get(at + 2) - x, d3 = transposed.get(at + 3) - x;
          float d4 = transposed.get(at + 4) - x, d5 = transposed.get(at + 5) - x;
          float d6 = transposed.get(at + 6) - x, d7 = transposed.get(at + 7) - x;
          s0 += d0 * d0; s1 += d1 * d1; s2 += d2 * d2; s3 += d3 * d3;
          s4 += d4 * d4; s5 += d5 * d5; s6 += d6 * d6; s7 += d7 * d7;
        }
        // in centroid order, so equal distances keep the first
        if (s0 < min) { min = s0; nearest = c; }
        if (s1 < min) { min = s1; nearest = c + 1; }
        if (s2 < min) { min = s2; nearest = c + 2; }
        if (s3 < min) { min = s3; nearest = c + 3; }
        if (s4 < min) { min = s4; nearest = c + 4; }
        if (s5 < min) { min = s5; nearest = c + 5; }
        if (s6 < min) { min = s6; nearest = c + 6; }
        if (s7 < min) { min = s7; nearest = c + 7; }
      }
      for (; c < clusterCount; c++) {
        float sum = 0;
        for (int t = 0; t < size; t++) {
          float diff = transposed.get(base + t * clusterCount + c) - (point.get(offset + t) - center.get(offset + t));
          sum += diff * diff;
        }
        if (sum < min) {
          min = sum;
          nearest = c;
        }
      }
      codes.set(m, (byte) nearest);
      total += min;
    }
    return total;
  }

  default void calculatePartialSelfMagnitudes(VectorFloat<?> codebook, int codebookIndex, int size, int clusterCount, VectorFloat<?> partialMagnitudes) {
    int codebookBase = codebookIndex * clusterCount;
    for (int i = 0; i < clusterCount; i++) {
      partialMagnitudes.set(codebookBase + i, dotProduct(codebook, i * size, codebook, i * size, size));
    }
  }

  float max(VectorFloat<?> v);
  float min(VectorFloat<?> v);

  /**
   * Dot products of one vector against {@code count} query vectors: {@code out[i] = dot(vector, queries[i])}.
   * Implementations tile several queries per pass so the vector is loaded once per tile.
   */
  default void dotProductMulti(VectorFloat<?> vector, VectorFloat<?>[] queries, int count, float[] out) {
    for (int i = 0; i < count; i++) {
      out[i] = dotProduct(vector, queries[i]);
    }
  }


  default float pqDecodedCosineSimilarity(ByteSequence<?> encoded, int clusterCount, VectorFloat<?> partialSums, VectorFloat<?> aMagnitude, float bMagnitude)
  {
    return pqDecodedCosineSimilarity(encoded, 0, encoded.length(), clusterCount, partialSums, aMagnitude, bMagnitude);
  }

  /** As the overload without {@code scratch}, gathering through it (see {@link #assembleAndSum(VectorFloat, int, ByteSequence, int, int, int[])}). */
  default float pqDecodedCosineSimilarity(ByteSequence<?> encoded, int encodedOffset, int encodedLength, int clusterCount,
                                          VectorFloat<?> partialSums, VectorFloat<?> aMagnitude, float bMagnitude, int[] scratch) {
    return pqDecodedCosineSimilarity(encoded, encodedOffset, encodedLength, clusterCount, partialSums, aMagnitude, bMagnitude);
  }

  default float pqDecodedCosineSimilarity(ByteSequence<?> encoded, int encodedOffset, int encodedLength, int clusterCount, VectorFloat<?> partialSums, VectorFloat<?> aMagnitude, float bMagnitude)
  {
    float sum = 0.0f;
    float aMag = 0.0f;

    for (int m = 0; m < encodedLength; ++m) {
      int centroidIndex = Byte.toUnsignedInt(encoded.get(m + encodedOffset));
      var index = m * clusterCount + centroidIndex;
      sum += partialSums.get(index);
      aMag += aMagnitude.get(index);
    }

    return (float) (sum / Math.sqrt(aMag * bMagnitude));
  }
  /**
   * Like {@link #min(VectorFloat)}, allowing providers to tune NVQ setup separately.
   * Does not modify the input; returns {@link Float#MAX_VALUE} for an empty vector.
   * The default delegates to the shared minimum implementation.
   */
  default float nvqMin(VectorFloat<?> vector) { return min(vector); }

  /**
   * Multiplies the NVQ setup vector in place. The default delegates to
   * {@link #scale(VectorFloat, float)}.
   */
  default void nvqScale(VectorFloat<?> vector, float multiplier) { scale(vector, multiplier); }

  /**
   * Returns a new NVQ setup vector containing {@code a - b}; neither input is modified.
   * Inputs must have equal dimensions. The default delegates to {@link #sub(VectorFloat, VectorFloat)}.
   */
  default VectorFloat<?> nvqSub(VectorFloat<?> a, VectorFloat<?> b) { return sub(a, b); }

  /**
   * Returns a new vector containing the difference of the specified NVQ setup regions.
   * Offsets and length are in float elements; both regions must be in bounds.
   * Neither input is modified, including when their storage overlaps.
   * The default delegates to the shared subtraction implementation.
   */
  default VectorFloat<?> nvqSub(VectorFloat<?> a, int aOffset, VectorFloat<?> b, int bOffset, int length) {
    return sub(a, aOffset, b, bOffset, length);
  }

  /**
   * Computes the dot product between a vector and a 8-bit quantized vector (described by its parameters).
   * We assume that the number of dimensions of the vector and the quantized vector match.
   * @param vector The query vector
   * @param bytes The byte sequence where the quantized vector is stored.
   * @param growthRate The growth rate of the logistic function
   * @param midpoint the midpoint of the logistic function
   * @param minValue The minimum value of the subvector
   * @param maxValue The maximum value of the subvector
   * @return the dot product
   */
  float nvqDotProduct8bit(VectorFloat<?> vector, ByteSequence<?> bytes, float growthRate, float midpoint, float minValue, float maxValue);

  /**
   * Computes the squared Euclidean distance between a vector and a 8-bit quantized vector (described by its parameters).
   * We assume that the number of dimensions of the vector and the quantized vector match.
   * @param vector The query vector
   * @param bytes The byte sequence where the quantized vector is stored.
   * @param growthRate The growth rate of the logistic function
   * @param midpoint the midpoint of the logistic function
   * @param minValue The minimum value of the subvector
   * @param maxValue The maximum value of the subvector
   * @return the squared Euclidean distance
   */
  float nvqSquareL2Distance8bit(VectorFloat<?> vector, ByteSequence<?> bytes, float growthRate, float midpoint, float minValue, float maxValue);

  /**
   * Computes the cosine similarity between a vector and a 8-bit quantized vector (described by its parameters).
   * We assume that the number of dimensions of the vector and the quantized vector match.
   * @param vector The query vector
   * @param bytes The byte sequence where the quantized vector is stored.
   * @param growthRate The growth rate of the logistic function
   * @param midpoint the midpoint of the logistic function
   * @param minValue The minimum value of the subvector
   * @param maxValue The maximum value of the subvector
   * @param centroid the global mean vector used to re-center the quantized subvectors.
   * @return the cosine similarity
   */
  float[] nvqCosine8bit(VectorFloat<?> vector, ByteSequence<?> bytes, float growthRate, float midpoint, float minValue, float maxValue, VectorFloat<?> centroid);

  /**
   * Whether NVQ scoring should use the packed cosine result instead of the array result.
   * The default is false because its packed implementation wraps the array-returning method.
   */
  default boolean supportsNvqCosine8bitPacked() { return false; }

  /**
   * Like {@link #nvqCosine8bit}, returning two floats as raw bits in a long:
   * low 32 bits contain the dot sum; high 32 bits contain the reconstructed squared magnitude.
   * Input layout is unchanged. The default packs the array-returning method's result.
   */
  default long nvqCosine8bitPacked(VectorFloat<?> vector, ByteSequence<?> bytes, float growthRate,
                                  float midpoint, float minValue, float maxValue, VectorFloat<?> centroid) {
    float[] result = nvqCosine8bit(vector, bytes, growthRate, midpoint, minValue, maxValue, centroid);
    return Integer.toUnsignedLong(Float.floatToRawIntBits(result[0]))
           | ((long)Float.floatToRawIntBits(result[1]) << 32);
  }

  /**
   * When computing distances, the unpacking of am NVQ quantized vector is faster if we do not do it in sequential order.
   * Hence, we shuffle the query so that it matches this order
   * See <a href="https://www.vldb.org/pvldb/vol16/p2132-afroozeh.pdf">this reference</a>
   * @param vector the vector to be shuffled
   */
  void nvqShuffleQueryInPlace8bit(VectorFloat<?> vector);

  /**
   * Quantize a subvector as an 8-bit quantized subvector.
   * @param vector The vector to quantized
   * @param growthRate The growth rate of the logistic function
   * @param midpoint the midpoint of the logistic function
   * @param minValue The minimum value of the subvector
   * @param maxValue The maximum value of the subvector
   * @param destination The vector where the reconstructed values are stored
   */
  void nvqQuantize8bit(VectorFloat<?> vector, float growthRate, float midpoint, float minValue, float maxValue, ByteSequence<?> destination);

  /**
   * Compute the squared error of quantizing the vector with NVQ.
   * @param vector The vector to quantized
   * @param growthRate The growth rate of the logistic function
   * @param midpoint the midpoint of the logistic function
   * @param minValue The minimum value of the subvector
   * @param maxValue The maximum value of the subvector
   * @param nBits the number of bits per dimension
   */
  float nvqLoss(VectorFloat<?> vector, float growthRate, float midpoint, float minValue, float maxValue, int nBits);

  /**
   * Compute the squared error of quantizing the vector with a uniform quantizer.
   * @param vector The vector to quantized
   * @param minValue The minimum value of the subvector
   * @param maxValue The maximum value of the subvector
   * @param nBits the number of bits per dimension
   */
  float nvqUniformLoss(VectorFloat<?> vector, float minValue, float maxValue, int nBits);

  // ------------------------------------------------------------------
  // ASH kernels (default scalar implementations)
  // ------------------------------------------------------------------

  /**
   * @return true if this backend provides a SIMD implementation of the masked-load kernel as described in the ASH paper.
   */
  default boolean supportsAshMaskedLoad() {
    return false;
  }

  /**
   * Why this provider cannot project ASH queries at {@code precision}, or null when it can.
   * {@link ASHQueryProjection#AUTO} and {@link ASHQueryProjection#FP32} are always supported.
   * Implementations answer without a trained model and cache the result.
   */
  default String ashQueryProjectionUnsupportedReason(ASHQueryProjection precision) {
    switch (precision) {
      case AUTO:
      case FP32: return null;
      case FP16:
      case INT8: {
        String provider = getClass().getSimpleName().replace("VectorUtilSupport", "");
        return precision.name() + " query projection needs the native provider (Java 22+ on Linux x86-64 or"
                + " AArch64); this JVM uses " + ("Default".equals(provider) ? "scalar" : provider)
                + ". Use auto or fp32.";
      }
      default: throw new AssertionError(precision);
    }
  }

  /** Immutable provider-specific projection, safe to share between query threads. */
  interface AshProjection {
    /** Writes the full matrix-vector product; input and output must not alias. */
    void project(float[] query, float[] out);

    /**
     * Projects the first {@code count} vectors, each stored in its own row.
     * All input rows must have the model's original dimension and output rows
     * its projected dimension. Output rows must be distinct and must not alias
     * any input row. Rows beyond count are ignored; count zero is a no-op.
     * Providers may batch the multiply; the default retains their single-vector
     * arithmetic without allocating temporary arrays.
     */
    default void projectBatch(float[][] inputs, float[][] outputs, int count) {
      validateBatch(inputs, outputs, count);
      for (int i = 0; i < count; i++) project(inputs[i], outputs[i]);
    }

    /**
     * Whether this view has a genuine multi-vector projection implementation.
     * Query dispatch uses this capability to avoid coordinating providers whose
     * batch method simply repeats singleton calls. This is a capability flag,
     * not a performance promise, and may become false after a native fallback.
     */
    default boolean supportsBatchProjection() { return false; }

    /** Validates a batch before any output is changed. */
    static void validateBatch(float[][] inputs, float[][] outputs, int count) {
      java.util.Objects.requireNonNull(inputs, "inputs");
      java.util.Objects.requireNonNull(outputs, "outputs");
      if (count < 0 || count > inputs.length || count > outputs.length)
        throw new IllegalArgumentException("Invalid ASH projection batch count: " + count);
      for (int i = 0; i < count; i++) {
        java.util.Objects.requireNonNull(inputs[i], "input row");
        java.util.Objects.requireNonNull(outputs[i], "output row");
        if (inputs[i].length != inputs[0].length || outputs[i].length != outputs[0].length)
          throw new IllegalArgumentException("Ragged ASH projection batch");
      }
      if (count <= 32) {
        // The normal encoding batch needs no temporary collection. For larger
        // API requests use linear validation rather than an unbounded scan.
        for (int i = 0; i < count; i++)
          for (int j = 0; j < count; j++)
            if (outputs[i] == inputs[j] || (j < i && outputs[i] == outputs[j]))
              throw new IllegalArgumentException("Aliased ASH projection batch");
      } else {
        var used = new java.util.IdentityHashMap<float[], Boolean>(count);
        for (int i = 0; i < count; i++) used.put(inputs[i], Boolean.TRUE);
        for (int i = 0; i < count; i++)
          if (used.put(outputs[i], Boolean.TRUE) != null)
            throw new IllegalArgumentException("Aliased ASH projection batch");
      }
    }

    /**
     * Returns an immutable view for query scoring, which may use lower operand
     * precision. Encoding/training must continue to use this original object.
     * The caller caches the returned view for the model's lifetime. Providers
     * without a query-specific representation return this same object.
     */
    default AshProjection forQueryScoring() {
      return forQueryScoring(ASHQueryProjection.fromSystemProperty());
    }

    /** As {@link #forQueryScoring()}, with an explicit precision instead of the system property. */
    default AshProjection forQueryScoring(ASHQueryProjection precision) {
      switch (precision) {
        case AUTO:
        case FP32: return this;
        case FP16:
        case INT8: throw new UnsupportedOperationException(precision.name() + " query projection needs the"
                + " native provider (Java 22+ on Linux x86-64 or AArch64). Use auto or fp32.");
        default: throw new AssertionError(precision);
      }
    }

    /** Operand precision of this prepared view; reporting must not initialize another view. */
    default String operandPrecision() { return "fp32"; }

    /** Additional backing storage, excluding the caller-owned matrix. */
    default long ramBytesUsed() { return 0L; }

    /** The part of {@link #ramBytesUsed} held in native memory, outside the Java heap. */
    default long nativeBytesUsed() { return 0L; }
  }

  /**
   * Prepares an immutable [projected dimension][original dimension] matrix once.
   * The caller must not mutate its rows after preparation. Providers may cache a
   * packed representation; each project call still prepares exactly one query.
   */
  default AshProjection prepareAshProjection(float[][] matrix) {
    java.util.Objects.requireNonNull(matrix, "matrix");
    if (matrix.length == 0 || matrix[0].length == 0)
      throw new IllegalArgumentException("ASH projection dimensions must be positive");
    int columns = matrix[0].length;
    for (float[] row : matrix) {
      if (row.length != columns) throw new IllegalArgumentException("Ragged ASH projection");
    }
    return (query, out) -> {
      if (query.length != columns || out.length != matrix.length || query == out)
        throw new IllegalArgumentException("ASH projection shape or aliasing mismatch");
      for (int row = 0; row < matrix.length; row++) out[row] = ashDotRow(matrix[row], query);
    };
  }

  /**
   * Dot product between a matrix row and a dense vector.
   * Used by ASH projection: {@code y_i = <A_i, x>}.
   *
   * Contract: Arow.length == x.length.
   * Default is scalar; SIMD backends may override.
   */
  default float ashDotRow(float[] Arow, float[] x) {
    assert Arow.length == x.length : "Arow.length != x.length";
    float acc = 0.0f;
    for (int i = 0; i < x.length; i++) {
      acc += Arow[i] * x[i];
    }
    return acc;
  }

  /**
   * Sums {@code tildeQ[qOffset + i]} over the set bits {@code i < d} of one vector's packed sign words.
   * The default is portable scalar code; SIMD backends override it.
   */
  default float ashMaskedAdd_512(float[] tildeQ,
                                         int qOffset,
                                         long[] allPackedVectors,
                                         int packedBase,
                                         int d,
                                         int words) {
    float sum = 0.0f;
    int baseDim = 0;

    for (int w = 0; w < words; w++) {
      long word = allPackedVectors[packedBase + w];

      // Standard bit-twiddling iteration (iterate only set bits)
      while (word != 0L) {
        int bit = Long.numberOfTrailingZeros(word);
        int idx = baseDim + bit;

        // Bounds check required for the last word
        if (idx < d) {
          sum += tildeQ[qOffset + idx];
        }

        // Clear the lowest set bit
        word &= (word - 1);
      }

      baseDim += 64;
    }
    return sum;
  }

  /**
   * Computes maskedAdd for a block slice of vectors stored in packed block-column-major form.
   * For each lane in [0, blockLen), writes:
   *   {@code outMaskedAdd[lane] = <tildeQ, b_lane>}
   * packedBits layout:
   *   packedBits[blockWordBase + w*blockSize + laneIndex] is 64-bit word w for that lane.
   * Default implementation is scalar bit-walk with a register accumulator per lane.
   * SIMD backends may override.
   */
  default void ashMaskedAddBlockAllWords(
          float[] tildeQ,
          int d,
          long[] packedBits,
          int packedBase,  // blockId * nWords * blockSize
          int nWords,
          int blockSize,
          int laneStart,
          int blockLen,
          float[] outMaskedAdd
  ) {
    assert laneStart >= 0;
    assert blockLen >= 0;
    assert laneStart + blockLen <= blockSize;
    assert outMaskedAdd.length >= blockLen : "outMaskedAdd too small";

    for (int lane = 0; lane < blockLen; lane++) {
      float maskedAdd = 0f; // register accumulator (critical!)
      int laneIndex = laneStart + lane;

      for (int w = 0; w < nWords; w++) {
        long word = packedBits[packedBase + (w * blockSize) + laneIndex];
        int baseDim = w * 64;

        while (word != 0L) {
          int bit = Long.numberOfTrailingZeros(word);
          int idx = baseDim + bit;
          if (idx < d) maskedAdd += tildeQ[idx];
          word &= (word - 1);
        }
      }

      outMaskedAdd[lane] = maskedAdd;
    }
  }

  /**
   * Optionally performs the existing coarse/fine NVQ growth-rate search in one
   * call. Returns NaN when unsupported; the caller then uses its Java search.
   * Implementations must preserve the candidate sequence and strict winner test.
   */
  default float tryNvqGrowthRate(VectorFloat<?> vector, float minValue, float maxValue, int nBits) {
    return Float.NaN;
  }

  /**
   * Sets the native BLAS thread count for calls made on the current thread, as
   * {@link io.github.jbellis.jvector.util.BlasThreads} requests. Returns the setting to restore
   * afterward, or -1 when this provider cannot control BLAS threads.
   */
  default int setBlasThreadsLocal(int threads) {
    return -1;
  }

  // In-place forms of dotProduct, cosine and squareDistance, for a second vector stored at a native address: its
  // floats are contiguous from that address in the given byte order, with no alignment required, and the caller keeps
  // them readable for the call. Providers that support them override every one; the default provider supports none.

  /** Whether this provider scores vectors stored at native addresses (the methods below that take a {@code long}). */
  default boolean supportsInPlaceScoring() { return false; }

  /** {@link #dotProduct(VectorFloat, VectorFloat)} with {@code b} the {@code a.length()} floats stored at address {@code b}. */
  default float dotProduct(VectorFloat<?> a, long b, ByteOrder bOrder) {
    return dotProduct(a, 0, b, bOrder, a.length());
  }

  /** {@link #dotProduct(VectorFloat, int, VectorFloat, int, int)} with {@code b} the floats stored at address {@code b}. */
  default float dotProduct(VectorFloat<?> a, int aoffset, long b, ByteOrder bOrder, int length) {
    throw new UnsupportedOperationException("This vector provider does not score vectors in place");
  }

  /** {@link #cosine(VectorFloat, VectorFloat)} with {@code b} the {@code a.length()} floats stored at address {@code b}. */
  default float cosine(VectorFloat<?> a, long b, ByteOrder bOrder) {
    return cosine(a, 0, b, bOrder, a.length());
  }

  /** {@link #cosine(VectorFloat, int, VectorFloat, int, int)} with {@code b} the floats stored at address {@code b}. */
  default float cosine(VectorFloat<?> a, int aoffset, long b, ByteOrder bOrder, int length) {
    throw new UnsupportedOperationException("This vector provider does not score vectors in place");
  }

  /** {@link #squareDistance(VectorFloat, VectorFloat)} with {@code b} the {@code a.length()} floats stored at address {@code b}. */
  default float squareDistance(VectorFloat<?> a, long b, ByteOrder bOrder) {
    return squareDistance(a, 0, b, bOrder, a.length());
  }

  /** {@link #squareDistance(VectorFloat, int, VectorFloat, int, int)} with {@code b} the floats stored at address {@code b}. */
  default float squareDistance(VectorFloat<?> a, int aoffset, long b, ByteOrder bOrder, int length) {
    throw new UnsupportedOperationException("This vector provider does not score vectors in place");
  }

  /** {@link #dotProduct(VectorFloat, VectorFloat)} of the {@code length} floats stored at addresses {@code a} and {@code b}, both in {@code order}. */
  default float dotProduct(long a, long b, ByteOrder order, int length) {
    throw new UnsupportedOperationException("This vector provider does not score vectors in place");
  }

  /** {@link #cosine(VectorFloat, VectorFloat)} of the {@code length} floats stored at addresses {@code a} and {@code b}, both in {@code order}. */
  default float cosine(long a, long b, ByteOrder order, int length) {
    throw new UnsupportedOperationException("This vector provider does not score vectors in place");
  }

  /** {@link #squareDistance(VectorFloat, VectorFloat)} of the {@code length} floats stored at addresses {@code a} and {@code b}, both in {@code order}. */
  default float squareDistance(long a, long b, ByteOrder order, int length) {
    throw new UnsupportedOperationException("This vector provider does not score vectors in place");
  }

  /**
   * The bulk form of {@link #dotProduct(VectorFloat, long, ByteOrder)}, with the contract of the bulk dotProduct, for
   * {@code q.length()} floats stored at each of {@code targets[0..count)}. A target address of 0 or less is skipped and
   * its result left unchanged, for the caller to score another way.
   */
  default void dotProduct(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
    for (int i = 0; i < count; i++) {
      if (targets[i] > 0) results[i] = dotProduct(q, targets[i], targetOrder);
    }
  }

  /** The bulk form of {@link #cosine(VectorFloat, long, ByteOrder)}; see {@link #dotProduct(VectorFloat, long[], ByteOrder, int, float[])}. */
  default void cosine(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
    for (int i = 0; i < count; i++) {
      if (targets[i] > 0) results[i] = cosine(q, targets[i], targetOrder);
    }
  }

  /** The bulk form of {@link #squareDistance(VectorFloat, long, ByteOrder)}; see {@link #dotProduct(VectorFloat, long[], ByteOrder, int, float[])}. */
  default void squareDistance(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
    for (int i = 0; i < count; i++) {
      if (targets[i] > 0) results[i] = squareDistance(q, targets[i], targetOrder);
    }
  }
}
