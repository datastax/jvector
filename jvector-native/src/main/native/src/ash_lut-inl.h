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

#ifndef JVECTOR_ASH_LUT_INL_H
#define JVECTOR_ASH_LUT_INL_H

// Included within JV_ISA. All sizes/pointers are checked by the Java binding.
// The block form of canonical ASH scoring: codes lane-interleaved in blocks (group pair p's byte for
// lane l at codes[p * stride + lane + l]), one fp32 lookup table of 16 entries per group (group g at
// lut[16 g]), and the table itself built from a rotated query in the scalar definition's order.

namespace {
template <class D>
HWY_INLINE hn::VFromD<D> AshLutGather(D d, const float *HWY_RESTRICT table, hn::VFromD<hn::Rebind<int32_t, D>> indices) {
#if HWY_TARGET <= HWY_AVX3
    // A register-wide 16-float permute is an AVX-512 instruction.
    if constexpr (hn::MaxLanes(d) == 16) {
        return hn::TableLookupLanes(hn::LoadU(d, table), hn::IndicesFromVec(d, indices));
    } else
#endif
    {
        return hn::GatherIndex(d, table, indices);
    }
}

// The level a field of a 1-, 2- or 4-bit canonical projection code decodes to (AsymmetricHashing.decodeProjectionComponent).
constexpr float AshLevel(int field, int bits) {
    if (bits == 1) return field != 0 ? 1.0f : -1.0f;
    const int exBits = bits - 1, magMask = (1 << exBits) - 1;
    const float mag = static_cast<float>(field & magMask) + 0.5f;
    return ((field >> exBits) & 1) != 0 ? mag : -mag;
}

struct AshLevelTables {
    float level4[16], low2[16], high2[16], sign1[4][16];
    constexpr AshLevelTables() : level4(), low2(), high2(), sign1() {
        for (int f = 0; f < 16; ++f) {
            level4[f] = AshLevel(f, 4);
            low2[f] = AshLevel(f & 3, 2);
            high2[f] = AshLevel(f >> 2, 2);
            for (int k = 0; k < 4; ++k) sign1[k][f] = (f & (1 << k)) != 0 ? 1.0f : -1.0f;
        }
    }
};
constexpr AshLevelTables kAshLevels{};
}  // namespace

// out[i] = sum over groups of lut[16 g + field(g, lane + i)] for i in [0, count), as ASHLutScoring.score
// defines it. The even and odd groups accumulate separately and are summed at the end, which breaks the dependency
// chain between consecutive groups. That is a different summation order from the Panama kernel's, so the two
// backends' fp32 results agree only to rounding, not bit for bit; both agree with the definition to the tolerance
// the tests assert.
void ash_lut_score_f32(const uint8_t *HWY_RESTRICT codes, const float *HWY_RESTRICT lut,
                       int groups, int stride, int lane, int count, float *HWY_RESTRICT out) {
    const hn::CappedTag<float, 16> d;
    const hn::Rebind<int32_t, decltype(d)> di;
    const hn::Rebind<uint8_t, decltype(d)> db;
    const int lanes = static_cast<int>(hn::Lanes(d));
    const auto low = hn::Set(di, 15);
    for (int base = 0; base < count; base += lanes) {
        const int active = std::min(lanes, count - base);
        const uint8_t *column = codes + lane + base;
        auto even = hn::Zero(d), odd = hn::Zero(d);
        int g = 0;
        for (; g + 1 < groups; g += 2) {
            const auto packed = hn::PromoteTo(di, hn::LoadN(db, column + static_cast<size_t>(g >> 1) * stride, active));
            even = hn::Add(even, AshLutGather(d, lut + static_cast<size_t>(g) * 16, hn::And(packed, low)));
            odd = hn::Add(odd, AshLutGather(d, lut + static_cast<size_t>(g + 1) * 16, hn::ShiftRight<4>(packed)));
        }
        if (g < groups) {   // an odd last group: the low nibble of its byte
            const auto packed = hn::PromoteTo(di, hn::LoadN(db, column + static_cast<size_t>(g >> 1) * stride, active));
            even = hn::Add(even, AshLutGather(d, lut + static_cast<size_t>(g) * 16, hn::And(packed, low)));
        }
        hn::StoreN(hn::Add(even, odd), d, out + base, active);
    }
}

// A query's lookup table for `groups` complete groups: entry = 0 + q[d0] * level0 + q[d1] * level1 + ... in slot
// order, each product and each sum rounded on its own, bit-identical to FusedASHLayout.buildQueryLut. The
// multiply-adds must not fuse: a fused product would round differently from the Java definition.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
void ash_build_query_lut_f32(const float *HWY_RESTRICT q, int groups, int bits, float *HWY_RESTRICT lut) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const hn::CappedTag<float, 16> d;
    const int lanes = static_cast<int>(hn::Lanes(d));
    const auto zero = hn::Zero(d);
    // A group's table is 16 floats. Nothing promises the vector length divides 16 (a scalable target may report, say,
    // 12 lanes for a 384-bit vector), so every store is bounded by what is left of the group: StoreU of a full vector
    // at c = 12 would write into the next group, and past the end of lut for the last one.
    if (bits == 4) {
        for (int g = 0; g < groups; ++g) {
            const auto qg = hn::Set(d, q[g]);
            for (int c = 0; c < 16; c += lanes) {
                hn::StoreN(hn::Add(zero, hn::Mul(qg, hn::LoadN(d, kAshLevels.level4 + c, 16 - c))), d, lut + static_cast<size_t>(g) * 16 + c, 16 - c);
            }
        }
    } else if (bits == 2) {
        for (int g = 0; g < groups; ++g) {
            const auto q0 = hn::Set(d, q[2 * g]), q1 = hn::Set(d, q[2 * g + 1]);
            for (int c = 0; c < 16; c += lanes) {
                const auto a = hn::Add(zero, hn::Mul(q0, hn::LoadN(d, kAshLevels.low2 + c, 16 - c)));
                hn::StoreN(hn::Add(a, hn::Mul(q1, hn::LoadN(d, kAshLevels.high2 + c, 16 - c))), d, lut + static_cast<size_t>(g) * 16 + c, 16 - c);
            }
        }
    } else {   // 1 bit: four sign fields per nibble
        for (int g = 0; g < groups; ++g) {
            const auto q0 = hn::Set(d, q[4 * g]), q1 = hn::Set(d, q[4 * g + 1]), q2 = hn::Set(d, q[4 * g + 2]), q3 = hn::Set(d, q[4 * g + 3]);
            for (int c = 0; c < 16; c += lanes) {
                auto v = hn::Add(zero, hn::Mul(q0, hn::LoadN(d, kAshLevels.sign1[0] + c, 16 - c)));
                v = hn::Add(v, hn::Mul(q1, hn::LoadN(d, kAshLevels.sign1[1] + c, 16 - c)));
                v = hn::Add(v, hn::Mul(q2, hn::LoadN(d, kAshLevels.sign1[2] + c, 16 - c)));
                v = hn::Add(v, hn::Mul(q3, hn::LoadN(d, kAshLevels.sign1[3] + c, 16 - c)));
                hn::StoreN(v, d, lut + static_cast<size_t>(g) * 16 + c, 16 - c);
            }
        }
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#endif  // JVECTOR_ASH_LUT_INL_H
