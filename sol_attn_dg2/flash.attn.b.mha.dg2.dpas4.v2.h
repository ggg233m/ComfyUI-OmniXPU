// DG2-native Flash Attention v5 (Sol-Attn v2) — zero-copy strided, Active KV List,
// in-place DPAS accumulator layout, p-outer/c-inner S*V, pre-scaled Q,
// sink_q-first scheduling, and XMX DPAS pooled tail reusing packedQ.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cstdint>

namespace dg2v5 {

using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
using namespace sycl::ext::intel::experimental::esimd;

#define DG2V5_ESIMD_INLINE inline __attribute__((always_inline))

constexpr int RPT = 8;
constexpr int WG = 32;
constexpr int QGRP = WG * RPT;   // 256 query rows per work-group
constexpr int BN = 64;           // 64 KV rows per tile
constexpr int KG = BN / 8;       // 8 K row groups of 8
constexpr int PG = BN / 16;      // 4 P/V row groups of 16
constexpr int DCHUNKS = 8;       // 128 / 16
constexpr float LOG2E = 1.4426950408889634f;
constexpr float MASKED_SCORE = -1.0e30f;

template <typename T> struct IsFp16 : std::false_type {};
template <> struct IsFp16<sycl::half> : std::true_type {};

template <typename ElemT>
DG2V5_ESIMD_INLINE simd<float, 64> dpas8x8(const simd<float, 64>& c,
                                           simd<uint32_t, 64> braw,
                                           const simd<ElemT, 128>& a) {
  simd<ElemT, 128> b = braw.template bit_cast_view<ElemT>();
  return dpas<8, 8, float>(c, b, a);
}

template <typename ElemT>
DG2V5_ESIMD_INLINE simd<float, 32> dpas8x4(const simd<float, 32>& c,
                                           simd<uint32_t, 64> braw,
                                           const simd<ElemT, 64>& a) {
  simd<ElemT, 128> b = braw.template bit_cast_view<ElemT>();
  return dpas<8, 4, float>(c, b, a);
}

// Kernel name tags for VTune visibility.
template <typename ElemT> struct PackQKernelV5;
template <typename ElemT> struct PackKvKernelV5;
template <typename ElemT, bool SPARSE> struct AttnKernelV5;
template <typename ElemT> struct PooledTailDpasKernelV5;

// ---------------------------------------------------------------------------
// Kernel 0: pack Q into DPAS A-operand layout, pre-scaled by scale * LOG2E.
// Supports arbitrary 128-aligned token & head strides (BTHD, QKV-slice, BHLD).
// ---------------------------------------------------------------------------
template <typename ElemT>
DG2V5_ESIMD_INLINE void packQDg2V5(
    uint8_t* packedQ,
    const uint8_t* qState,
    uint32_t qLen,
    int64_t qTokStride128,
    int64_t qHeadStride128,
    float scaleLog2e,
    sycl::nd_item<1>& ndi,
    int headOffset) {
  const int gid = static_cast<int>(ndi.get_group_linear_id());
  const int lid = static_cast<int>(ndi.get_local_linear_id());
  const int qTiles = (static_cast<int>(qLen) + QGRP - 1) / QGRP;
  const int headLocal = gid / qTiles;
  const int headIdx = headLocal + headOffset;
  const int qTile = gid % qTiles;
  const int qrowBase = qTile * QGRP + lid * RPT;
  const size_t threadOff =
      ((static_cast<size_t>(headLocal) * qTiles + qTile) * WG + lid) *
      (RPT * 128);

  simd<ElemT, RPT * 128> qrows = 0;
#pragma unroll
  for (int r = 0; r < RPT; r++) {
    const int qrow = qrowBase + r;
    if (qrow < static_cast<int>(qLen)) {
      const ElemT* qp = reinterpret_cast<const ElemT*>(qState) +
                        (static_cast<int64_t>(qrow) * qTokStride128 +
                         static_cast<int64_t>(headIdx) * qHeadStride128) * 128;
#pragma unroll
      for (int c = 0; c < DCHUNKS; c++) {
        simd<ElemT, 16> raw = block_load<ElemT, 16>(qp + c * 16, overaligned_tag<16>{});
        simd<float, 16> scaled = convert<float>(raw) * scaleLog2e;
        qrows.template select<16, 1>(r * 128 + c * 16) = convert<ElemT>(scaled);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < DCHUNKS; c++) {
    simd<ElemT, 128> block;
#pragma unroll
    for (int r = 0; r < RPT; r++) {
      block.template select<16, 1>(r * 16) =
          qrows.template select<16, 1>(r * 128 + c * 16);
    }
    block_store<ElemT, 128>(
        reinterpret_cast<ElemT*>(packedQ) + threadOff + c * 128,
        block,
        overaligned_tag<16>{});
  }
}

// ---------------------------------------------------------------------------
// Kernel 1: pack K and V into global VNNI operand layouts (vectorized).
// Supports arbitrary 128-aligned token & head strides.
// ---------------------------------------------------------------------------
template <typename ElemT>
DG2V5_ESIMD_INLINE void packKvDg2V5(
    uint8_t* packedK,
    uint8_t* packedV,
    const uint8_t* kState,
    const uint8_t* vState,
    uint32_t kvLen,
    int64_t kTokStride128,
    int64_t kHeadStride128,
    int64_t vTokStride128,
    int64_t vHeadStride128,
    sycl::nd_item<1>& ndi,
    int headOffset) {
  constexpr int VP = BN / 2;  // 32 V row pairs
  const int gid = static_cast<int>(ndi.get_group_linear_id());
  const int lid = static_cast<int>(ndi.get_local_linear_id());
  const int nTiles = (static_cast<int>(kvLen) + BN - 1) / BN;
  const int headLocal = gid / nTiles;
  const int headIdx = headLocal + headOffset;
  const int tile = gid % nTiles;
  const int kvBase = tile * BN;
  const size_t tileOff =
      (static_cast<size_t>(headLocal) * nTiles + tile) * BN * 64;

  // ---- K pack: vectorized VNNI transpose via bit_cast_view<uint32_t> ----
  {
    const int g = lid >> 2;         // 0..7
    const int c0 = (lid & 3) << 1;  // 0, 2, 4, 6
#pragma unroll
    for (int cc = 0; cc < 2; cc++) {
      const int c = c0 + cc;
      simd<uint32_t, 64> words = 0;
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const int row = kvBase + g * 8 + r;
        if (row < static_cast<int>(kvLen)) {
          const ElemT* kp = reinterpret_cast<const ElemT*>(kState) +
                            (static_cast<int64_t>(row) * kTokStride128 +
                             static_cast<int64_t>(headIdx) * kHeadStride128) * 128 +
                            c * 16;
          simd<ElemT, 16> chunk = block_load<ElemT, 16>(kp, overaligned_tag<16>{});
          words.template select<8, 8>(r) = chunk.template bit_cast_view<uint32_t>();
        }
      }
      block_store<uint32_t, 64>(
          reinterpret_cast<uint32_t*>(packedK) + tileOff +
              (g * DCHUNKS + c) * 64,
          words,
          overaligned_tag<16>{});
    }
  }

  // ---- V pack: vectorized row-pair interleave ----
  {
    const int pair = lid;  // 0..31 (VP == WG == 32)
    const int row0 = kvBase + pair * 2;
    const int row1 = row0 + 1;
    const ElemT* vp0 = reinterpret_cast<const ElemT*>(vState) +
                       (static_cast<int64_t>(row0) * vTokStride128 +
                        static_cast<int64_t>(headIdx) * vHeadStride128) * 128;
    const ElemT* vp1 = reinterpret_cast<const ElemT*>(vState) +
                       (static_cast<int64_t>(row1) * vTokStride128 +
                        static_cast<int64_t>(headIdx) * vHeadStride128) * 128;
    const bool valid0 = row0 < static_cast<int>(kvLen);
    const bool valid1 = row1 < static_cast<int>(kvLen);
#pragma unroll
    for (int c = 0; c < DCHUNKS; c++) {
      simd<uint16_t, 16> lo16 = 0;
      simd<uint16_t, 16> hi16 = 0;
      if (valid0) {
        lo16 = block_load<uint16_t, 16>(
            reinterpret_cast<const uint16_t*>(vp0 + c * 16), overaligned_tag<16>{});
      }
      if (valid1) {
        hi16 = block_load<uint16_t, 16>(
            reinterpret_cast<const uint16_t*>(vp1 + c * 16), overaligned_tag<16>{});
      }
#pragma unroll
      for (int h = 0; h < 2; h++) {
        simd<uint16_t, 8> lo8 = lo16.template select<8, 1>(8 * h);
        simd<uint16_t, 8> hi8 = hi16.template select<8, 1>(8 * h);
        simd<uint32_t, 8> w = convert<uint32_t>(lo8) | (convert<uint32_t>(hi8) << 16);
        block_store<uint32_t, 8>(
            reinterpret_cast<uint32_t*>(packedV) + tileOff +
                ((pair / 8) * DCHUNKS + c) * 128 + h * 64 + (pair % 8) * 8,
            w,
            overaligned_tag<16>{});
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Main Flash Attention (Dense & Sparse via Active KV List).
//   - Active KV List: zero branches and zero empty barriers in mainloop.
//   - In-place DPAS acc[16]: eliminates 2048 float reg moves/tile, saves 16 GRFs.
//   - S*V loop order: p outer (0..3), c inner (0..7) -> 16 independent DPAS/p.
//   - Pre-scaled packedQ: zero per-tile SCALE/LOG2E multiplies.
//   - Softmax without rescaleCur + single anyUpdated rescale guard.
//   - sink_q-first WG shift (qTileShift) to hide heavy-WG wave tails.
// ---------------------------------------------------------------------------
template <typename ElemT, bool SPARSE>
DG2V5_ESIMD_INLINE void attnDg2V5(
    const uint8_t* packedQ,
    const uint8_t* packedK,
    const uint8_t* packedV,
    uint8_t* out,
    uint32_t qLen,
    uint32_t kvLen,
    int64_t oTokStride128,
    int64_t oHeadStride128,
    const uint16_t* activeIdx,
    const int32_t* activeCount,
    const int32_t* wgOrder,
    float* rowStats,
    sycl::nd_item<1>& ndi,
    int headOffset) {
  constexpr int KSTAGE = 0;
  constexpr int VSTAGE = BN * 64 * 4;        // 16 KB
  constexpr int FSTAGE = 2 * BN * 64 * 4;    // 32 KB (SLM-broadcast loopTiles + post-loop meta)
  constexpr int SLM_TOTAL = SPARSE ? (FSTAGE + 64) : FSTAGE;

  const int gid = static_cast<int>(ndi.get_group_linear_id());
  const int lid = static_cast<int>(ndi.get_local_linear_id());
  const int nTiles = (static_cast<int>(kvLen) + BN - 1) / BN;
  const int qTiles = (static_cast<int>(qLen) + QGRP - 1) / QGRP;
  const int wgIdx =
      (SPARSE && wgOrder != nullptr) ? static_cast<int>(wgOrder[gid]) : gid;
  const int headLocal = wgIdx / qTiles;
  const int headIdx = headLocal + headOffset;
  const int qTile = wgIdx % qTiles;
  const int qrowBaseInit = qTile * QGRP + lid * RPT;

  slm_init(SLM_TOTAL);

  // Pre-compute loop-invariant pointers and stash post-loop indices in SLM
  // so GRF pressure stays low inside the mainloop -> IGC keeps full {Atomic}
  // dpas.8x8 systolic macro chaining (~49+ Atomic pairs) + EU Fusion ON!
  const ElemT* qPackPtr =
      reinterpret_cast<const ElemT*>(packedQ) +
      ((static_cast<size_t>(headLocal) * qTiles + qTile) * WG + lid) *
          (RPT * 128);
  const uint32_t* kHeadPtr =
      reinterpret_cast<const uint32_t*>(packedK) +
      static_cast<size_t>(headLocal) * nTiles * BN * 64;
  const uint32_t* vHeadPtr =
      reinterpret_cast<const uint32_t*>(packedV) +
      static_cast<size_t>(headLocal) * nTiles * BN * 64;
  const uint16_t* myAct = SPARSE
      ? (activeIdx + (static_cast<size_t>(headIdx) * qTiles + qTile) * nTiles)
      : nullptr;

  if constexpr (SPARSE) {
    if (lid == 0) {
      simd<uint32_t, 4> meta;
      meta[0] = static_cast<uint32_t>(
          activeCount[static_cast<size_t>(headIdx) * qTiles + qTile]);
      meta[1] = static_cast<uint32_t>(headIdx);
      meta[2] = static_cast<uint32_t>(qTile * QGRP);
      meta[3] = 0u;
      slm_block_store<uint32_t, 4>(FSTAGE, meta, overaligned_tag<16>{});
    }
    barrier();
  }
  const int loopTiles = SPARSE
      ? static_cast<int>(
            slm_block_load<uint32_t, 4>(FSTAGE, overaligned_tag<16>{})[0])
      : nTiles;

  float mArr[RPT];
  float lArr[RPT];
  simd<float, RPT * 128> acc = 0.0f;
  simd<ElemT, RPT * PG * 16> pChunkAll = 0;
#pragma unroll
  for (int r = 0; r < RPT; r++) {
    mArr[r] = -3.402823466e+38f;
    lArr[r] = 0.0f;
  }

  for (int ai = 0; ai < loopTiles; ai++) {
    const int t = SPARSE ? static_cast<int>(myAct[ai]) : ai;
    const size_t tOff = static_cast<size_t>(t) * BN * 64;

    // ---- Stage packed K and V into separate SLM regions ----
#pragma unroll
    for (int i = 0; i < BN / 32; i++) {
      const int idx = lid * (BN / 32) + i;
      simd<uint32_t, 64> kw = block_load<uint32_t, 64>(
          kHeadPtr + tOff + idx * 64, overaligned_tag<16>{});
      slm_block_store(KSTAGE + idx * 256, kw, overaligned_tag<16>{});
    }
#pragma unroll
    for (int i = 0; i < BN / 32; i++) {
      const int idx = lid * (BN / 32) + i;
      simd<uint32_t, 64> vw = block_load<uint32_t, 64>(
          vHeadPtr + tOff + idx * 64, overaligned_tag<16>{});
      slm_block_store(VSTAGE + idx * 256, vw, overaligned_tag<16>{});
    }
    barrier();

    // ---- QK^T: 2-way interleaved (c64_0, c64_1) ----
    {
#pragma unroll
      for (int p = 0; p < PG; p++) {
        const int g0 = p * 2;
        const int g1 = g0 + 1;
        simd<float, 64> c64_0 = 0.0f;
        simd<float, 64> c64_1 = 0.0f;
#pragma unroll 4
        for (int c = 0; c < DCHUNKS; c++) {
          simd<ElemT, 128> a =
              block_load<ElemT, 128>(qPackPtr + c * 128, overaligned_tag<16>{});
          simd<uint32_t, 64> bk0 = slm_block_load<uint32_t, 64>(
              KSTAGE + (g0 * DCHUNKS + c) * 256, overaligned_tag<16>{});
          simd<uint32_t, 64> bk1 = slm_block_load<uint32_t, 64>(
              KSTAGE + (g1 * DCHUNKS + c) * 256, overaligned_tag<16>{});
          c64_0 = dpas8x8<ElemT>(c64_0, bk0, a);
          c64_1 = dpas8x8<ElemT>(c64_1, bk1, a);
        }
#pragma unroll
        for (int r = 0; r < RPT; r++) {
          simd<ElemT, 16> srow;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            float s0 = static_cast<float>(c64_0[r * 8 + i]);
            s0 = (t * BN + g0 * 8 + i >= static_cast<int>(kvLen)) ? MASKED_SCORE : s0;
            srow[i] = static_cast<ElemT>(s0);
          }
#pragma unroll
          for (int i = 0; i < 8; i++) {
            float s1 = static_cast<float>(c64_1[r * 8 + i]);
            s1 = (t * BN + g1 * 8 + i >= static_cast<int>(kvLen)) ? MASKED_SCORE : s1;
            srow[8 + i] = static_cast<ElemT>(s1);
          }
          pChunkAll.template select<16, 1>(p * RPT * 16 + r * 16) = srow;
        }
      }
    }

    // ---- Online Softmax ----
#pragma unroll
    for (int r = 0; r < RPT; r++) {
      simd<float, BN> svec = 0;
#pragma unroll
      for (int p = 0; p < PG; p++) {
        simd<ElemT, 16> sh = pChunkAll.template select<16, 1>(p * RPT * 16 + r * 16);
        svec.template select<16, 1>(p * 16) = convert<float>(sh);
      }
      const float mTile = __ESIMD_NS::detail::reduce<
          float, float, BN, __ESIMD_NS::detail::esimd_apply_reduced_max>(svec);
      const float oldM = mArr[r];
      float newM = oldM;
      float rescalePrev = 1.0f;
      if (mTile > oldM) {
        newM = mTile;
        rescalePrev =
            __ESIMD_NS::exp2<float, 1>(simd<float, 1>(oldM - newM))[0];
      }
      svec = __ESIMD_NS::exp2<float, BN>(svec - newM);
      float lTile = 0.0f;
#pragma unroll
      for (int p = 0; p < PG; p++) {
        simd<float, 16> p16 = svec.template select<16, 1>(p * 16);
        lTile += __ESIMD_NS::detail::reduce<
            float, float, 16, __ESIMD_NS::detail::esimd_apply_sum>(p16);
        pChunkAll.template select<16, 1>(p * RPT * 16 + r * 16) =
            convert<ElemT>(p16);
      }
      lArr[r] = lArr[r] * rescalePrev + lTile;
      mArr[r] = newM;
      acc.template select<128, 1>(r * 128) =
          acc.template select<128, 1>(r * 128) * rescalePrev;
    }

    // ---- S*V: accumulator in row-major simd<float, 1024>, overlapped b0/b1 ----
#pragma unroll
    for (int c = 0; c < DCHUNKS; c++) {
      simd<float, 64> accH0 = 0;
      simd<float, 64> accH1 = 0;
#pragma unroll
      for (int r = 0; r < RPT; r++) {
        accH0.template select<8, 1>(r * 8) =
            acc.template select<8, 1>(r * 128 + c * 16);
        accH1.template select<8, 1>(r * 8) =
            acc.template select<8, 1>(r * 128 + c * 16 + 8);
      }
#pragma unroll
      for (int p = 0; p < PG; p++) {
        simd<ElemT, 128> a =
            pChunkAll.template select<RPT * 16, 1>(p * RPT * 16);
        simd<uint32_t, 64> b0 = slm_block_load<uint32_t, 64>(
            VSTAGE + ((p * DCHUNKS + c) * 2) * 256, overaligned_tag<16>{});
        simd<uint32_t, 64> b1 = slm_block_load<uint32_t, 64>(
            VSTAGE + ((p * DCHUNKS + c) * 2 + 1) * 256, overaligned_tag<16>{});
        accH0 = dpas8x8<ElemT>(accH0, b0, a);
        accH1 = dpas8x8<ElemT>(accH1, b1, a);
      }
#pragma unroll
      for (int r = 0; r < RPT; r++) {
        acc.template select<8, 1>(r * 128 + c * 16) =
            accH0.template select<8, 1>(r * 8);
        acc.template select<8, 1>(r * 128 + c * 16 + 8) =
            accH1.template select<8, 1>(r * 8);
      }
    }
    barrier();
  }

  int postHeadIdx = headIdx;
  int qrowBase = qrowBaseInit;
  if constexpr (SPARSE) {
    simd<uint32_t, 4> meta = slm_block_load<uint32_t, 4>(FSTAGE, overaligned_tag<16>{});
    postHeadIdx = static_cast<int>(meta[1]);
    qrowBase = static_cast<int>(meta[2]) + lid * RPT;
  }

  // ---- Write exact-block softmax state in log2 units (when sparse) ----
  if constexpr (SPARSE) {
#pragma unroll
    for (int r = 0; r < RPT; r++) {
      const int qrow = qrowBase + r;
      if (qrow < static_cast<int>(qLen)) {
        float* rs =
            rowStats + (static_cast<size_t>(postHeadIdx) * qLen + qrow) * 2;
        rs[0] = mArr[r];
        rs[1] = lArr[r];
      }
    }
  }

  // ---- Output normalization + strided store ----
#pragma unroll
  for (int r = 0; r < RPT; r++) {
    const int qrow = qrowBase + r;
    if (qrow < static_cast<int>(qLen)) {
      const float invL = (lArr[r] > 0.0f) ? (1.0f / lArr[r]) : 0.0f;
      ElemT* op = reinterpret_cast<ElemT*>(out) +
                  (static_cast<int64_t>(qrow) * oTokStride128 +
                   static_cast<int64_t>(postHeadIdx) * oHeadStride128) * 128;
#pragma unroll
      for (int c = 0; c < DCHUNKS; c++) {
        simd<float, 16> outv = acc.template select<16, 1>(r * 128 + c * 16);
        outv = outv * invL;
        if constexpr (IsFp16<ElemT>::value) {
          outv.merge(65504.0f, outv > 65504.0f);
          outv.merge(-65504.0f, outv < -65504.0f);
        }
        block_store<ElemT, 16>(op + c * 16, convert<ElemT>(outv), overaligned_tag<16>{});
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: XMX DPAS8x8 Pooled Tail (RPT=8, 1 WG per 256-row qTile) reusing
//   packedQ inside the head-chunk pass.
//   Uses dpas<8,8> (no DG2 dpas.8x4 silicon erratum) + SLM-broadcast nDrop so
//   DG2 EU Fusion stays ENABLED (2x EU throughput + 2x SLM reuse -> ~3x faster).
// ---------------------------------------------------------------------------
template <typename ElemT>
DG2V5_ESIMD_INLINE void pooledTailDpasDg2V5(
    const uint8_t* packedQ,
    const ElemT* kCentB,      // [H, N, 128]
    const ElemT* vMeanB,      // [H, N, 128]
    const float* log2Blen,    // [N] log2(block_len)
    const uint16_t* dropIdx,  // [H, qTiles, N]
    const int32_t* dropCount, // [H, qTiles]
    const float* rowStats,    // [H, qLen, 2] (mEx in log2 units, lEx)
    uint8_t* out,
    uint32_t qLen,
    int nBlocks,
    int64_t oTokStride128,
    int64_t oHeadStride128,
    sycl::nd_item<1>& ndi,
    int headOffset) {
  constexpr int KSTAGE = 0;
  constexpr int VSTAGE = BN * 64 * 4;           // 16 KB
  constexpr int LSTAGE = 2 * BN * 64 * 4;       // 32 KB (64 floats = 256 B)
  constexpr int NSTAGE = LSTAGE + BN * 4;       // 32.25 KB (SLM-broadcast nDrop)
  constexpr int SLM_TOTAL = NSTAGE + 64;

  const int gid = static_cast<int>(ndi.get_group_linear_id());
  const int lid = static_cast<int>(ndi.get_local_linear_id());
  const int qTiles = (static_cast<int>(qLen) + QGRP - 1) / QGRP;
  const int headLocal = gid / qTiles;
  const int headIdx = headLocal + headOffset;
  const int qTile = gid % qTiles;

  slm_init(SLM_TOTAL);

  if (lid == 0) {
    simd<uint32_t, 4> nv = static_cast<uint32_t>(
        dropCount[static_cast<size_t>(headIdx) * qTiles + qTile]);
    slm_block_store<uint32_t, 4>(NSTAGE, nv, overaligned_tag<16>{});
  }
  barrier();
  const int nDrop = static_cast<int>(
      slm_block_load<uint32_t, 4>(NSTAGE, overaligned_tag<16>{})[0]);

  const uint16_t* myDrop =
      dropIdx + (static_cast<size_t>(headIdx) * qTiles + qTile) * nBlocks;
  const ElemT* headK = kCentB + static_cast<size_t>(headIdx) * nBlocks * 128;
  const ElemT* headV = vMeanB + static_cast<size_t>(headIdx) * nBlocks * 128;
  const ElemT* qPackPtr =
      reinterpret_cast<const ElemT*>(packedQ) +
      ((static_cast<size_t>(headLocal) * qTiles + qTile) * WG + lid) * (RPT * 128);
  const int qrowBase = qTile * QGRP + lid * RPT;

  float mArr[RPT];
  float lArr[RPT];
  simd<float, RPT * 128> acc = 0.0f;
  simd<ElemT, RPT * PG * 16> pChunkAll = 0;
#pragma unroll
  for (int r = 0; r < RPT; r++) {
    mArr[r] = -3.402823466e+38f;
    lArr[r] = 0.0f;
  }

  for (int dt = 0; dt < nDrop; dt += BN) {
    // 1. Stage 64 dropped log2(block_len) biases via LSC slm_block_store
    if (lid < 16) {
      simd<float, 4> b4;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int jj = dt + lid * 4 + i;
        b4[i] = (jj < nDrop) ? log2Blen[myDrop[jj]] : MASKED_SCORE;
      }
      slm_block_store<float, 4>(LSTAGE + lid * 16, b4, overaligned_tag<16>{});
    }

    // 2. Cooperatively pack 64 dropped kCentB rows into KSTAGE (VNNI)
    {
      const int g = lid >> 2;
      const int c0 = (lid & 3) << 1;
#pragma unroll
      for (int cc = 0; cc < 2; cc++) {
        const int c = c0 + cc;
        simd<uint32_t, 64> words = 0;
#pragma unroll
        for (int r = 0; r < 8; r++) {
          const int di = dt + g * 8 + r;
          if (di < nDrop) {
            const int blk = static_cast<int>(myDrop[di]);
            simd<ElemT, 16> chunk = block_load<ElemT, 16>(
                headK + static_cast<size_t>(blk) * 128 + c * 16,
                overaligned_tag<16>{});
            words.template select<8, 8>(r) =
                chunk.template bit_cast_view<uint32_t>();
          }
        }
        slm_block_store(KSTAGE + (g * DCHUNKS + c) * 256, words,
                        overaligned_tag<16>{});
      }
    }

    // 3. Cooperatively pack 64 dropped vMeanB rows into VSTAGE (VNNI)
    {
      const int pair = lid;
      const int di0 = dt + pair * 2;
      const int di1 = di0 + 1;
      const bool v0 = di0 < nDrop;
      const bool v1 = di1 < nDrop;
      const ElemT* vp0 = v0 ? (headV + static_cast<size_t>(myDrop[di0]) * 128) : nullptr;
      const ElemT* vp1 = v1 ? (headV + static_cast<size_t>(myDrop[di1]) * 128) : nullptr;
#pragma unroll
      for (int c = 0; c < DCHUNKS; c++) {
        simd<uint16_t, 16> lo16 = 0;
        simd<uint16_t, 16> hi16 = 0;
        if (v0) {
          lo16 = block_load<uint16_t, 16>(
              reinterpret_cast<const uint16_t*>(vp0 + c * 16), overaligned_tag<16>{});
        }
        if (v1) {
          hi16 = block_load<uint16_t, 16>(
              reinterpret_cast<const uint16_t*>(vp1 + c * 16), overaligned_tag<16>{});
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
          simd<uint16_t, 8> lo8 = lo16.template select<8, 1>(8 * h);
          simd<uint16_t, 8> hi8 = hi16.template select<8, 1>(8 * h);
          simd<uint32_t, 8> w = convert<uint32_t>(lo8) | (convert<uint32_t>(hi8) << 16);
          slm_block_store(
              VSTAGE + (((pair / 8) * DCHUNKS + c) * 2 + h) * 256 +
                  (pair % 8) * 32,
              w, overaligned_tag<16>{});
        }
      }
    }
    barrier();

    // 4. QK^T: 2-way interleaved dpas8x8 + log2(block_len) bias
    {
#pragma unroll
      for (int p = 0; p < PG; p++) {
        const int g0 = p * 2;
        const int g1 = g0 + 1;
        simd<float, 64> c64_0 = 0.0f;
        simd<float, 64> c64_1 = 0.0f;
#pragma unroll 4
        for (int c = 0; c < DCHUNKS; c++) {
          simd<ElemT, 128> a =
              block_load<ElemT, 128>(qPackPtr + c * 128, overaligned_tag<16>{});
          simd<uint32_t, 64> bk0 = slm_block_load<uint32_t, 64>(
              KSTAGE + (g0 * DCHUNKS + c) * 256, overaligned_tag<16>{});
          simd<uint32_t, 64> bk1 = slm_block_load<uint32_t, 64>(
              KSTAGE + (g1 * DCHUNKS + c) * 256, overaligned_tag<16>{});
          c64_0 = dpas8x8<ElemT>(c64_0, bk0, a);
          c64_1 = dpas8x8<ElemT>(c64_1, bk1, a);
        }
        simd<float, 8> bias0 =
            slm_block_load<float, 8>(LSTAGE + g0 * 32, overaligned_tag<16>{});
        simd<float, 8> bias1 =
            slm_block_load<float, 8>(LSTAGE + g1 * 32, overaligned_tag<16>{});
#pragma unroll
        for (int r = 0; r < RPT; r++) {
          simd<ElemT, 16> srow;
          srow.template select<8, 1>(0) =
              convert<ElemT>(c64_0.template select<8, 1>(r * 8) + bias0);
          srow.template select<8, 1>(8) =
              convert<ElemT>(c64_1.template select<8, 1>(r * 8) + bias1);
          pChunkAll.template select<16, 1>(p * RPT * 16 + r * 16) = srow;
        }
      }
    }

    // 5. Online softmax
#pragma unroll
    for (int r = 0; r < RPT; r++) {
      simd<float, BN> svec = 0;
#pragma unroll
      for (int p = 0; p < PG; p++) {
        simd<ElemT, 16> sh = pChunkAll.template select<16, 1>(p * RPT * 16 + r * 16);
        svec.template select<16, 1>(p * 16) = convert<float>(sh);
      }
      const float mTile = __ESIMD_NS::detail::reduce<
          float, float, BN, __ESIMD_NS::detail::esimd_apply_reduced_max>(svec);
      const float oldM = mArr[r];
      float newM = oldM;
      float rescalePrev = 1.0f;
      if (mTile > oldM) {
        newM = mTile;
        rescalePrev =
            __ESIMD_NS::exp2<float, 1>(simd<float, 1>(oldM - newM))[0];
      }
      svec = __ESIMD_NS::exp2<float, BN>(svec - newM);
      float lTile = 0.0f;
#pragma unroll
      for (int p = 0; p < PG; p++) {
        simd<float, 16> p16 = svec.template select<16, 1>(p * 16);
        lTile += __ESIMD_NS::detail::reduce<
            float, float, 16, __ESIMD_NS::detail::esimd_apply_sum>(p16);
        pChunkAll.template select<16, 1>(p * RPT * 16 + r * 16) =
            convert<ElemT>(p16);
      }
      lArr[r] = lArr[r] * rescalePrev + lTile;
      mArr[r] = newM;
      acc.template select<128, 1>(r * 128) =
          acc.template select<128, 1>(r * 128) * rescalePrev;
    }

    // 6. S*V: dpas8x8 matching AttnKernelV5
#pragma unroll
    for (int c = 0; c < DCHUNKS; c++) {
      simd<float, 64> accH0 = 0;
      simd<float, 64> accH1 = 0;
#pragma unroll
      for (int r = 0; r < RPT; r++) {
        accH0.template select<8, 1>(r * 8) =
            acc.template select<8, 1>(r * 128 + c * 16);
        accH1.template select<8, 1>(r * 8) =
            acc.template select<8, 1>(r * 128 + c * 16 + 8);
      }
#pragma unroll
      for (int p = 0; p < PG; p++) {
        simd<ElemT, 128> a =
            pChunkAll.template select<RPT * 16, 1>(p * RPT * 16);
        simd<uint32_t, 64> b0 = slm_block_load<uint32_t, 64>(
            VSTAGE + ((p * DCHUNKS + c) * 2) * 256, overaligned_tag<16>{});
        simd<uint32_t, 64> b1 = slm_block_load<uint32_t, 64>(
            VSTAGE + ((p * DCHUNKS + c) * 2 + 1) * 256, overaligned_tag<16>{});
        accH0 = dpas8x8<ElemT>(accH0, b0, a);
        accH1 = dpas8x8<ElemT>(accH1, b1, a);
      }
#pragma unroll
      for (int r = 0; r < RPT; r++) {
        acc.template select<8, 1>(r * 128 + c * 16) =
            accH0.template select<8, 1>(r * 8);
        acc.template select<8, 1>(r * 128 + c * 16 + 8) =
            accH1.template select<8, 1>(r * 8);
      }
    }
    barrier();
  }

  // ---- Merge pooled partial (mArr, lArr, acc) with exact (mEx, lEx, oEx) ----
  if (nDrop > 0) {
#pragma unroll
    for (int r = 0; r < RPT; r++) {
      const int qrow = qrowBase + r;
      if (qrow < static_cast<int>(qLen)) {
        simd<float, 2> st = block_load<float, 2>(
            rowStats + (static_cast<size_t>(headIdx) * qLen + qrow) * 2);
        const float mEx = st[0];
        const float lEx = st[1];
        const float mPo = mArr[r];
        const float lPo = lArr[r];
        const bool hasExact = lEx > 0.0f;
        const float mNew = (hasExact && mEx > mPo) ? mEx : mPo;
        const float wEx = hasExact
            ? __ESIMD_NS::exp2<float, 1>(simd<float, 1>(mEx - mNew))[0]
            : 0.0f;
        const float wPo =
            __ESIMD_NS::exp2<float, 1>(simd<float, 1>(mPo - mNew))[0];
        const float lNew = lEx * wEx + lPo * wPo;
        const float invL = (lNew > 0.0f) ? (1.0f / lNew) : 0.0f;
        const float exScale = (lEx * wEx) * invL;
        const float poScale = wPo * invL;

        ElemT* op = reinterpret_cast<ElemT*>(out) +
                    (static_cast<int64_t>(qrow) * oTokStride128 +
                     static_cast<int64_t>(headIdx) * oHeadStride128) * 128;
#pragma unroll
        for (int c = 0; c < DCHUNKS; c++) {
          simd<float, 16> poVec = acc.template select<16, 1>(r * 128 + c * 16);
          simd<float, 16> outv;
          if (hasExact) {
            simd<float, 16> oEx = convert<float>(
                block_load<ElemT, 16>(op + c * 16, overaligned_tag<16>{}));
            outv = oEx * exScale + poVec * poScale;
          } else {
            outv = poVec * poScale;
          }
          block_store<ElemT, 16>(op + c * 16, convert<ElemT>(outv), overaligned_tag<16>{});
        }
      }
    }
  }
}

struct V5Scratch {
  void* packedQ = nullptr;
  void* packedK = nullptr;
  void* packedV = nullptr;
};

template <typename ElemT>
inline void runSdpV5(
    const void* q,
    const void* k,
    const void* v,
    const void* alpha,
    void* out,
    int qLen,
    int kvLen,
    int headQ,
    int64_t qTokStride128, int64_t qHeadStride128,
    int64_t kTokStride128, int64_t kHeadStride128,
    int64_t vTokStride128, int64_t vHeadStride128,
    int64_t oTokStride128, int64_t oHeadStride128,
    float scale,
    int headChunk,
    sycl::queue& queue,
    const V5Scratch& scratch,
    const uint16_t* activeIdx = nullptr,
    const int32_t* activeCount = nullptr,
    const int32_t* wgOrder = nullptr,
    float* rowStats = nullptr,
    const ElemT* kCentB = nullptr,
    const ElemT* vMeanB = nullptr,
    const float* log2Blen = nullptr,
    const uint16_t* dropIdx = nullptr,
    const int32_t* dropCount = nullptr) {
  const int nTiles = (kvLen + BN - 1) / BN;
  const int qTiles = (qLen + QGRP - 1) / QGRP;
  const float scaleLog2e = scale * LOG2E;
  const int chunkHeads = std::max(1, std::min(headQ, headChunk));
  const bool sparse = (activeIdx != nullptr && activeCount != nullptr);
  const bool doTail = sparse && (dropIdx != nullptr && dropCount != nullptr &&
                                 kCentB != nullptr && vMeanB != nullptr &&
                                 log2Blen != nullptr && rowStats != nullptr);

  for (int h0 = 0; h0 < headQ; h0 += chunkHeads) {
    const int hn = std::min(chunkHeads, headQ - h0);
    const int32_t* chunkOrder =
        (wgOrder != nullptr) ? (wgOrder + static_cast<size_t>(h0) * qTiles) : nullptr;
    queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for<PackQKernelV5<ElemT>>(
          sycl::nd_range<1>(sycl::range<1>(size_t(hn) * qTiles * WG),
                            sycl::range<1>(WG)),
          [=](sycl::nd_item<1> ndi) SYCL_ESIMD_KERNEL {
            packQDg2V5<ElemT>(
                static_cast<uint8_t*>(scratch.packedQ),
                static_cast<const uint8_t*>(q),
                static_cast<uint32_t>(qLen),
                qTokStride128, qHeadStride128, scaleLog2e, ndi, h0);
          });
    });
    queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for<PackKvKernelV5<ElemT>>(
          sycl::nd_range<1>(sycl::range<1>(size_t(hn) * nTiles * WG),
                            sycl::range<1>(WG)),
          [=](sycl::nd_item<1> ndi) SYCL_ESIMD_KERNEL {
            packKvDg2V5<ElemT>(
                static_cast<uint8_t*>(scratch.packedK),
                static_cast<uint8_t*>(scratch.packedV),
                static_cast<const uint8_t*>(k),
                static_cast<const uint8_t*>(v),
                static_cast<uint32_t>(kvLen),
                kTokStride128, kHeadStride128,
                vTokStride128, vHeadStride128, ndi, h0);
          });
    });
    if (sparse) {
      queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<AttnKernelV5<ElemT, true>>(
            sycl::nd_range<1>(sycl::range<1>(size_t(hn) * qTiles * WG),
                              sycl::range<1>(WG)),
            [=](sycl::nd_item<1> ndi) SYCL_ESIMD_KERNEL {
              attnDg2V5<ElemT, true>(
                  static_cast<const uint8_t*>(scratch.packedQ),
                  static_cast<const uint8_t*>(scratch.packedK),
                  static_cast<const uint8_t*>(scratch.packedV),
                  static_cast<uint8_t*>(out),
                  static_cast<uint32_t>(qLen),
                  static_cast<uint32_t>(kvLen),
                  oTokStride128,
                  oHeadStride128,
                  activeIdx, activeCount, chunkOrder, rowStats, ndi, h0);
            });
      });
    } else {
      queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<AttnKernelV5<ElemT, false>>(
            sycl::nd_range<1>(sycl::range<1>(size_t(hn) * qTiles * WG),
                              sycl::range<1>(WG)),
            [=](sycl::nd_item<1> ndi) SYCL_ESIMD_KERNEL {
              attnDg2V5<ElemT, false>(
                  static_cast<const uint8_t*>(scratch.packedQ),
                  static_cast<const uint8_t*>(scratch.packedK),
                  static_cast<const uint8_t*>(scratch.packedV),
                  static_cast<uint8_t*>(out),
                  static_cast<uint32_t>(qLen),
                  static_cast<uint32_t>(kvLen),
                  oTokStride128,
                  oHeadStride128,
                  nullptr, nullptr, nullptr, nullptr, ndi, h0);
            });
      });
    }
    if (doTail) {
      queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<PooledTailDpasKernelV5<ElemT>>(
            sycl::nd_range<1>(sycl::range<1>(size_t(hn) * qTiles * WG),
                              sycl::range<1>(WG)),
            [=](sycl::nd_item<1> ndi) SYCL_ESIMD_KERNEL {
              pooledTailDpasDg2V5<ElemT>(
                  static_cast<const uint8_t*>(scratch.packedQ),
                  kCentB, vMeanB, log2Blen,
                  dropIdx, dropCount, rowStats,
                  static_cast<uint8_t*>(out),
                  static_cast<uint32_t>(qLen),
                  nTiles, oTokStride128, oHeadStride128, ndi, h0);
            });
      });
    }
  }
}

}  // namespace dg2v5
