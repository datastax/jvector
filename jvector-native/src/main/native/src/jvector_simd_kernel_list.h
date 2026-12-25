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

// X-Macro list of all SIMD kernels.
// To add a new kernel, simply add a new KERNEL_ENTRY line here.
// The macro will auto-generate:
//   - Namespace declarations in jvector_simd_kernels.h
//   - KernelVTable struct members
//   - Vtable initializers for AVX3_SPR, AVX3_DL, AVX3, AVX2, SSE42
//   - Public API wrapper functions
//   - Public C API declarations in jvector_simd.h
//
// KERNEL_ENTRY format:
//   KERNEL_ENTRY(return_type, function_name, (param_declarations), (param_names))
//   - param_declarations: full parameter list with types and names
//   - param_names: just the parameter names for forwarding calls

#ifndef JVECTOR_SIMD_KERNEL_LIST_H
#define JVECTOR_SIMD_KERNEL_LIST_H

// ASH C=1 ABI contract:
//   codes: ceil(capacity/B) complete blocks, each ceil(groups/2)*B + 5*B bytes.
//   lut:   groups*16 read-only floats, out: capacity writable floats, no aliasing.
//   groups/capacity are positive, B is 8/16/32. Inputs use FusedASHLayout bytes.
//   Return 0 on success, 1 for a nonzero landmark, 2 for an invalid shape/pointer.
//   Output may be partially written on error. No allocation, pointer retention,
//   callbacks, or blocking are permitted: ordinary graph calls use critical FFM.

// ASH preparation/symmetric ABI contracts (all pointers are borrowed synchronously):
//   project: positive rows/cols, row-major matrix[rows*cols], query[cols], out[rows].
//   batch: nonnegative count; input[count*cols] and out[count*rows] are row-major.
//          Matrix is tiled in output groups of 32, each [cols][tileRows]; the
//          last tile is not padded. FP32, no batch-size cap or internal threads.
//   pair: nonnegative dimensions, bits in {1,2,4}; binary uint64 words for bits=1,
//         canonical little-endian packed bytes otherwise. Padding bits are ignored.
//   LUT: nonnegative groups/count, positive stride, 0 <= lane <= lane+count <= stride;
//        codes[ceil(groups/2)*stride], lut[groups*32] signed shorts, out[count].
//   i8 batch: model packed by the caller (see ash_projection_i8-inl.h), scratch of
//          16 * paddedCols bytes + 64 * paddedRows bytes; returns 0, 2 (invalid shape,
//          nothing written) or 3 (query scale underflow); 4 where unavailable.
//   Writable outputs must not alias read-only inputs. Callers validate buffer sizes.

// clang-format off
#define JVECTOR_SIMD_KERNEL_LIST \
    /* Vector similarity */ \
    KERNEL_ENTRY(float, cosine_f32, (const float *a, size_t aoffset, const float *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    KERNEL_ENTRY(float, dot_product_f32, (const float *a, size_t aoffset, const float *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    KERNEL_ENTRY(float, euclidean_f32, (const float *a, size_t aoffset, const float *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    /* The three above with b stored big-endian, at any address. */ \
    KERNEL_ENTRY(float, cosine_f32_be, (const float *a, size_t aoffset, const float *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    KERNEL_ENTRY(float, dot_product_f32_be, (const float *a, size_t aoffset, const float *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    KERNEL_ENTRY(float, euclidean_f32_be, (const float *a, size_t aoffset, const float *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    KERNEL_ENTRY(float, cosine_f32_be_be, (const float *a, size_t aoffset, const float *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    KERNEL_ENTRY(float, dot_product_f32_be_be, (const float *a, size_t aoffset, const float *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    KERNEL_ENTRY(float, euclidean_f32_be_be, (const float *a, size_t aoffset, const float *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    /* One query against two targets: score(q, t0) in the low 32 bits, score(q, t1) in the high; bit-identical to single-pair calls. */ \
    /* Keep three pointer arguments: the JDK 22 downcall stub is then 319 bytes, under C2's FreqInlineSize of 325, so it inlines */ \
    /* and heap segments are scalar-replaced; a fourth pointer makes it 408 bytes. */ \
    KERNEL_ENTRY(uint64_t, cosine_f32_x2, (const float *q, const float *t0, const float *t1, size_t length), (q, t0, t1, length)) \
    KERNEL_ENTRY(uint64_t, dot_product_f32_x2, (const float *q, const float *t0, const float *t1, size_t length), (q, t0, t1, length)) \
    KERNEL_ENTRY(uint64_t, euclidean_f32_x2, (const float *q, const float *t0, const float *t1, size_t length), (q, t0, t1, length)) \
    /* The three above with t0 and t1 stored big-endian, at any address. */ \
    KERNEL_ENTRY(uint64_t, cosine_f32_x2_be, (const float *q, const float *t0, const float *t1, size_t length), (q, t0, t1, length)) \
    KERNEL_ENTRY(uint64_t, dot_product_f32_x2_be, (const float *q, const float *t0, const float *t1, size_t length), (q, t0, t1, length)) \
    KERNEL_ENTRY(uint64_t, euclidean_f32_x2_be, (const float *q, const float *t0, const float *t1, size_t length), (q, t0, t1, length)) \
    /* Element-wise arithmetic and reductions */ \
    KERNEL_ENTRY(void, add_in_place_f32, (float *v1, const float *v2, size_t length), (v1, v2, length)) \
    KERNEL_ENTRY(void, add_scalar_in_place_f32, (float *v1, float value, size_t length), (v1, value, length)) \
    KERNEL_ENTRY(void, sub_in_place_f32, (float *v1, const float *v2, size_t length), (v1, v2, length)) \
    KERNEL_ENTRY(void, sub_scalar_in_place_f32, (float *v1, float value, size_t length), (v1, value, length)) \
    KERNEL_ENTRY(void, sub_f32, (const float *a, size_t aoffset, const float *b, size_t boffset, float *res, size_t length), (a, aoffset, b, boffset, res, length)) \
    KERNEL_ENTRY(void, sub_scalar_f32, (const float *a, size_t aoffset, float value, float *res, size_t length), (a, aoffset, value, res, length)) \
    KERNEL_ENTRY(void, scale_f32, (float *v, float multiplier, size_t length), (v, multiplier, length)) \
    KERNEL_ENTRY(float, max_f32, (const float *v, size_t length), (v, length)) \
    KERNEL_ENTRY(float, min_f32, (const float *v, size_t length), (v, length)) \
    KERNEL_ENTRY(void, min_in_place_f32, (float *v1, const float *v2, size_t length), (v1, v2, length)) \
    KERNEL_ENTRY(float, sum_f32, (const float *v, size_t length), (v, length)) \
    /* PQ training */ \
    KERNEL_ENTRY(void, scale_to_f32, (const float *source, float *destination, size_t destinationOffset, float multiplier, size_t length), (source, destination, destinationOffset, multiplier, length)) \
    KERNEL_ENTRY(void, subtract_add_in_place_f32, (float *oldSum, float *newSum, const float *point, size_t length), (oldSum, newSum, point, length)) \
    /* PQ kernels */ \
    KERNEL_ENTRY(int, closest_centroid_f32, (const float *point, size_t pointOffset, const float *centroids, int centroidCount, size_t dimension), (point, pointOffset, centroids, centroidCount, dimension)) \
    KERNEL_ENTRY(float, assemble_and_sum_f32, (const float *data, int dataBase, const unsigned char *baseOffsets, int baseOffsetsOffset, size_t baseOffsetsLength), (data, dataBase, baseOffsets, baseOffsetsOffset, baseOffsetsLength)) \
    KERNEL_ENTRY(float, assemble_and_sum_pq_f32, (const float *data, size_t subspaceCount, const unsigned char *baseOffsets1, int baseOffsetsOffset1, const unsigned char *baseOffsets2, int baseOffsetsOffset2, int clusterCount), (data, subspaceCount, baseOffsets1, baseOffsetsOffset1, baseOffsets2, baseOffsetsOffset2, clusterCount)) \
    /* Two PQ codes scored straight from equal-width codebooks: dot product (dot != 0) or squared distance. */ \
    KERNEL_ENTRY(float, pq_code_pair_f32, (const float *codebooks, int clusterCount, int width, size_t subspaceCount, const unsigned char *code1, int offset1, const unsigned char *code2, int offset2, int dot), (codebooks, clusterCount, width, subspaceCount, code1, offset1, code2, offset2, dot)) \
    KERNEL_ENTRY(float, pq_decoded_cosine_similarity_f32, (const unsigned char *baseOffsets, int baseOffsetsOffset, size_t baseOffsetsLength, int clusterCount, const float *partialSums, const float *aMagnitude, float bMagnitude), (baseOffsets, baseOffsetsOffset, baseOffsetsLength, clusterCount, partialSums, aMagnitude, bMagnitude)) \
    KERNEL_ENTRY(void, calculate_partial_sums_dot_f32, (const float *codebook, int codebookIndex, size_t size, int clusterCount, const float *query, int queryOffset, float *partialSums), (codebook, codebookIndex, size, clusterCount, query, queryOffset, partialSums)) \
    KERNEL_ENTRY(void, calculate_partial_sums_euclidean_f32, (const float *codebook, int codebookIndex, size_t size, int clusterCount, const float *query, int queryOffset, float *partialSums), (codebook, codebookIndex, size, clusterCount, query, queryOffset, partialSums)) \
    KERNEL_ENTRY(void, calculate_partial_sums_self_magnitude_f32, (const float *codebook, int codebookIndex, size_t size, int clusterCount, float *partialSums), (codebook, codebookIndex, size, clusterCount, partialSums)) \
    /* The whole PQ query table from transposed codebooks (dot != 0: dot product, else squared distance). */ \
    KERNEL_ENTRY(void, calculate_partial_sums_transposed_f32, (const float *transposed, const int *subspaceSizes, const int *subspaceOffsets, int subspaceCount, int clusterCount, const float *query, const float *center, int dot, float *partialSums), (transposed, subspaceSizes, subspaceOffsets, subspaceCount, clusterCount, query, center, dot, partialSums)) \
    /* PQ codes for one point from transposed codebooks; returns the sum of the chosen squared distances. */ \
    KERNEL_ENTRY(float, closest_centroids_transposed_f32, (const float *transposed, const int *subspaceSizes, const int *subspaceOffsets, int subspaceCount, int clusterCount, const float *point, const float *center, unsigned char *codes), (transposed, subspaceSizes, subspaceOffsets, subspaceCount, clusterCount, point, center, codes)) \
    /* ASH preparation and exact packed construction scoring; synchronous leaf calls. */ \
    KERNEL_ENTRY(void, ash_project_f32, (const float *matrix, const float *query, int rows, int cols, float *out), (matrix, query, rows, cols, out)) \
    KERNEL_ENTRY(void, ash_project_batch_f32, (const float *matrix, const float *inputs, int rows, int cols, int count, float *out), (matrix, inputs, rows, cols, count, out)) \
    /* INT8 query projection with exact VNNI dot products: 1 on the VNNI tiers, else 0. */ \
    KERNEL_ENTRY(int, ash_project_i8_available, (void), ()) \
    KERNEL_ENTRY(int, ash_project_batch_i8, (const int8_t *packed, const float *rowScales, const int32_t *rowSums, int rows, int cols, const float *inputs, int count, unsigned char *scratch, float *out), (packed, rowScales, rowSums, rows, cols, inputs, count, scratch, out)) \
    KERNEL_ENTRY(float, ash_symmetric_dot, (const void *a, const void *b, int dimensions, int bits), (a, b, dimensions, bits)) \
    KERNEL_ENTRY(void, ash_symmetric_dot_rows, (const void *query, const void *rows, int stride, int count, int dimensions, int bits, float *out), (query, rows, stride, count, dimensions, bits, out)) \
    KERNEL_ENTRY(void, ash_symmetric_lut_i16, (const unsigned char *codes, const int16_t *lut, int groups, int stride, int lane, int count, float *out), (codes, lut, groups, stride, lane, count, out)) \
    /* Canonical ASH dot using the prepared query LUT. */ \
    KERNEL_ENTRY(float, ash_canonical_lut_dot_f32, (const unsigned char *code, const float *lut, int groups), (code, lut, groups)) \
    /* Contiguous canonical 4-bit dot; avoids the 16x larger query LUT. */ \
    KERNEL_ENTRY(float, ash_projection_dot_4bit_f32, (const float *query, const unsigned char *code, int dimensions), (query, code, dimensions)) \
    /* Contiguous canonical 2-bit dot; decodes in registers instead of gathering from the query LUT. */ \
    KERNEL_ENTRY(float, ash_projection_dot_2bit_f32, (const float *query, const unsigned char *code, int dimensions), (query, code, dimensions)) \
    /* Whole-neighborhood C=1 ASH, one downcall including headers and similarity. */ \
    KERNEL_ENTRY(int, ash_score_neighborhood_c1_f32, (const unsigned char *codes, const float *lut, float landmarkDot, int groups, int blockSize, int capacity, float *out), (codes, lut, landmarkDot, groups, blockSize, capacity, out)) \
    /* Whole-neighborhood C=1 ASH for offset-binary codes (3, 5-9 bits) with an INT8 query. */ \
    KERNEL_ENTRY(int, ash_score_neighborhood_i8_c1, (const unsigned char *codes, const int8_t *q, float invScale, float center, float landmarkDot, int bits, int units, int blockSize, int capacity, float *out), (codes, q, invScale, center, landmarkDot, bits, units, blockSize, capacity, out)) \
    /* The two neighborhood kernels for a EUCLIDEAN model: they write 1 / (1 + max(0, perEstimate * e)). */ \
    KERNEL_ENTRY(int, ash_score_neighborhood_c1_f32_euclidean, (const unsigned char *codes, const float *lut, float landmarkDot, float perEstimate, int groups, int blockSize, int capacity, float *out), (codes, lut, landmarkDot, perEstimate, groups, blockSize, capacity, out)) \
    KERNEL_ENTRY(int, ash_score_neighborhood_i8_c1_euclidean, (const unsigned char *codes, const int8_t *q, float invScale, float center, float landmarkDot, float perEstimate, int bits, int units, int blockSize, int capacity, float *out), (codes, q, invScale, center, landmarkDot, perEstimate, bits, units, blockSize, capacity, out)) \
    /* NVQ kernels */ \
    KERNEL_ENTRY(void, nvq_quantize_8bit, (const float *vector, size_t length, float alpha, float x0, float minValue, float maxValue, unsigned char *destination), (vector, length, alpha, x0, minValue, maxValue, destination)) \
    KERNEL_ENTRY(float, nvq_loss, (const float *vector, size_t length, float alpha, float x0, float minValue, float maxValue, int nBits), (vector, length, alpha, x0, minValue, maxValue, nBits)) \
    KERNEL_ENTRY(float, nvq_uniform_loss, (const float *vector, size_t length, float minValue, float maxValue, int nBits), (vector, length, minValue, maxValue, nBits)) \
    KERNEL_ENTRY(float, nvq_growth_rate, (const float *vector, size_t length, float minValue, float maxValue, int nBits), (vector, length, minValue, maxValue, nBits)) \
    KERNEL_ENTRY(float, nvq_square_l2_distance_8bit, (const float *vector, const unsigned char *quantized, size_t length, float alpha, float x0, float minValue, float maxValue), (vector, quantized, length, alpha, x0, minValue, maxValue)) \
    KERNEL_ENTRY(float, nvq_dot_product_8bit, (const float *vector, const unsigned char *quantized, size_t length, float alpha, float x0, float minValue, float maxValue), (vector, quantized, length, alpha, x0, minValue, maxValue)) \
    KERNEL_ENTRY(int64_t, nvq_cosine_8bit_packed, (const float *vector, const unsigned char *quantized, size_t length, float alpha, float x0, float minValue, float maxValue, const float *centroid), (vector, quantized, length, alpha, x0, minValue, maxValue, centroid)) \
    KERNEL_ENTRY(void, nvq_shuffle_query_in_place_8bit, (float *vector, size_t length), (vector, length)) \
    /* Int8 byte-vector similarity (VNNI-accelerated on AVX3_DL+) */ \
    KERNEL_ENTRY(float, dot_product_i8, (const int8_t *a, size_t aoffset, const int8_t *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    KERNEL_ENTRY(float, euclidean_i8, (const int8_t *a, size_t aoffset, const int8_t *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    KERNEL_ENTRY(float, cosine_i8, (const int8_t *a, size_t aoffset, const int8_t *b, size_t boffset, size_t length), (a, aoffset, b, boffset, length)) \
    /* Exact int8 dot products of q[qoffset..) with count rows stride bytes apart: a gathered batch in one call. */ \
    KERNEL_ENTRY(void, dot_rows_i8, (const int8_t *q, size_t qoffset, const int8_t *rows, size_t stride, size_t count, size_t length, int32_t *out), (q, qoffset, rows, stride, count, length, out)) \
    KERNEL_ENTRY(void, nearest_aint8, (const int8_t *vectors, size_t vector_stride, const int32_t *queries, size_t query_count, const int8_t *rows, size_t stride, size_t dimension, size_t first, size_t count, const float *bars, int32_t *hit_counts, int32_t *hit_rows, float *hit_distances), (vectors, vector_stride, queries, query_count, rows, stride, dimension, first, count, bars, hit_counts, hit_rows, hit_distances)) \
    KERNEL_ENTRY(void, distances_aint8, (const int8_t *query, size_t query_offset, const int8_t *array0, const int8_t *array1, const int8_t *array2, const int8_t *array3, const int64_t *where, size_t count, size_t dimension, const int64_t *next, size_t next_count, float *distances), (query, query_offset, array0, array1, array2, array3, where, count, dimension, next, next_count, distances))
    /* ── ADD NEW KERNEL_ENTRY LINES ABOVE THIS LINE ── */
// clang-format on

#endif // JVECTOR_SIMD_KERNEL_LIST_H

