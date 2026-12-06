// DG2 Sol-Attn v2: zero-copy strided Q/K/V/Out, XMX bmm routing,
// fused route selection + Active/Drop index compaction (zero 320-fill loop),
// Active KV List + DPAS-native acc[16] attention, and XMX DPAS pooled tail.

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/library.h>

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "flash.attn.b.mha.dg2.dpas4.v2.h"

namespace omni_xpu_sol_attn_v2 {
namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

struct SolBlockStatsV2Kernel;
struct SolFusedRouteCompactKernel;
struct SolCompactFromMaskKernel;

// ---------------------------------------------------------------------------
// 1. Strided block_stats_bf16: computes block means of Q/K/V directly from
//    strided bf16 Q/K/V into contiguous [B, H, N, 128] bf16 tensors plus
//    [N] log2(block_len) fp32 table.
// ---------------------------------------------------------------------------
void block_stats_v2(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    at::Tensor& qCentB, at::Tensor& kCentB, at::Tensor& vMeanB,
    at::Tensor& log2Blen,
    int B, int T, int H, int N,
    int64_t qBatchStride128, int64_t qTokStride128, int64_t qHeadStride128,
    int64_t kBatchStride128, int64_t kTokStride128, int64_t kHeadStride128,
    int64_t vBatchStride128, int64_t vTokStride128, int64_t vHeadStride128,
    sycl::queue& queue) {
  const auto* qp = reinterpret_cast<const bf16*>(q.data_ptr());
  const auto* kp = reinterpret_cast<const bf16*>(k.data_ptr());
  const auto* vp = reinterpret_cast<const bf16*>(v.data_ptr());
  auto* qc = reinterpret_cast<bf16*>(qCentB.data_ptr());
  auto* kc = reinterpret_cast<bf16*>(kCentB.data_ptr());
  auto* vm = reinterpret_cast<bf16*>(vMeanB.data_ptr());
  auto* lb = log2Blen.data_ptr<float>();
  constexpr int SG = 32;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<SolBlockStatsV2Kernel>(
        sycl::nd_range<1>(sycl::range<1>(size_t(B) * H * N * SG),
                          sycl::range<1>(SG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int gid = int(item.get_group_linear_id());
          const int lane = int(item.get_local_linear_id());
          const int b = gid / (H * N);
          const int h = (gid / N) % H;
          const int n = gid % N;
          const int row0 = n * 64;
          if (row0 >= T) return;
          const int rows = sycl::min(64, T - row0);

          if (b == 0 && h == 0 && lane == 0) {
            lb[n] = sycl::log2(float(rows));
          }

          float qacc[4] = {0.f, 0.f, 0.f, 0.f};
          float kacc[4] = {0.f, 0.f, 0.f, 0.f};
          float vacc[4] = {0.f, 0.f, 0.f, 0.f};
          const int64_t qBH = b * qBatchStride128 + h * qHeadStride128;
          const int64_t kBH = b * kBatchStride128 + h * kHeadStride128;
          const int64_t vBH = b * vBatchStride128 + h * vHeadStride128;
          for (int r = 0; r < rows; ++r) {
            const int64_t row = row0 + r;
            const bf16* qr = qp + (qBH + row * qTokStride128) * 128;
            const bf16* kr = kp + (kBH + row * kTokStride128) * 128;
            const bf16* vr = vp + (vBH + row * vTokStride128) * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int d = lane + i * SG;
              qacc[i] += float(qr[d]);
              kacc[i] += float(kr[d]);
              vacc[i] += float(vr[d]);
            }
          }
          const float inv = 1.0f / float(rows);
          const size_t outOff = ((size_t(b) * H + h) * N + n) * 128;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int d = lane + i * SG;
            qc[outOff + d] = bf16(qacc[i] * inv);
            kc[outOff + d] = bf16(kacc[i] * inv);
            vm[outOff + d] = bf16(vacc[i] * inv);
          }
        });
  });
}

// ---------------------------------------------------------------------------
// 2. Fused route selection + exactness rules (sink_blocks, sink_q, diag +-1)
//    + Active/Drop uint16 index compaction for a band of qTiles.
//    Zero extra fill_ launches!
//    Input scoresBand: [BH, qn * per, N] bf16 (from XMX at::bmm, unscaled)
// ---------------------------------------------------------------------------
void fused_route_and_compact_tau(
    const at::Tensor& scoresBand,  // [BH, liveRows, N] bf16
    at::Tensor& activeIdx,         // [BH, qTiles, N] uint16
    at::Tensor& activeCount,       // [BH, qTiles] int32
    at::Tensor& dropIdx,           // [BH, qTiles, N] uint16
    at::Tensor& dropCount,         // [BH, qTiles] int32
    int BH, int qTiles, int qt0, int qn, int liveRows, int per, int N,
    float scale, float tau,
    int sinkStart, int sinkEnd, int sinkQTile0, int sinkQTile1,
    sycl::queue& queue) {
  const auto* sp = reinterpret_cast<const bf16*>(scoresBand.data_ptr());
  auto* actPtr = activeIdx.data_ptr<uint16_t>();
  auto* actCnt = activeCount.data_ptr<int32_t>();
  auto* drpPtr = dropIdx.data_ptr<uint16_t>();
  auto* drpCnt = dropCount.data_ptr<int32_t>();

  constexpr int WG = 128;
  constexpr int SG = 16;
  const int totalWG = BH * qn;

  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> smaxAcc(sycl::range<1>(N), cgh);
    sycl::local_accessor<uint8_t, 1> maskAcc(sycl::range<1>(N), cgh);
    cgh.parallel_for<SolFusedRouteCompactKernel>(
        sycl::nd_range<1>(sycl::range<1>(size_t(totalWG) * WG),
                          sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const auto grp = item.get_group();
          const int gid = int(item.get_group_linear_id());
          const int lid = int(item.get_local_linear_id());
          const int bh = gid / qn;
          const int lqt = gid % qn;
          const int qt = qt0 + lqt;

          float* smax = smaxAcc.get_pointer();
          uint8_t* mask = maskAcc.get_pointer();

          // Special fast-path: sink_q tile keeps ALL N blocks exact!
          const bool isSinkQ = (qt >= sinkQTile0 && qt < sinkQTile1);
          const size_t listBase = (size_t(bh) * qTiles + qt) * N;
          if (isSinkQ) {
            for (int nk = lid; nk < N; nk += WG) {
              actPtr[listBase + nk] = static_cast<uint16_t>(nk);
            }
            if (lid == 0) {
              actCnt[size_t(bh) * qTiles + qt] = N;
              drpCnt[size_t(bh) * qTiles + qt] = 0;
            }
            return;
          }

          // Pass 1: fold `per` query rows into blockMax[nk] + accumulate sum
          const int r0 = lqt * per;
          const int r1 = sycl::min(r0 + per, liveRows);
          const bf16* bandHead = sp + size_t(bh) * liveRows * N;

          float localSum = 0.0f;
          for (int nk = lid; nk < N; nk += WG) {
            float mx = -3.402823466e+38f;
            for (int r = r0; r < r1; ++r) {
              float v = float(bandHead[size_t(r) * N + nk]) * scale;
              mx = sycl::fmax(mx, v);
            }
            smax[nk] = mx;
            localSum += mx;
          }
          const float totalSum = sycl::reduce_over_group(grp, localSum, sycl::plus<float>());
          const float mean = totalSum / float(N);
          float localVar = 0.0f;
          for (int nk = lid; nk < N; nk += WG) {
            const float diff = smax[nk] - mean;
            localVar += diff * diff;
          }
          const float totalVar = sycl::reduce_over_group(grp, localVar, sycl::plus<float>());
          const float thr = mean + tau * sycl::sqrt(sycl::fmax(0.0f, totalVar / float(N)));

          // Diagonal +-1 span for this qTile
          const int qb0 = qt * per;
          const int qb1 = sycl::min(N, qb0 + per);
          const int diag0 = sycl::max(0, qb0 - 1);
          const int diag1 = sycl::min(N, qb1 + 1);

          for (int nk = lid; nk < N; nk += WG) {
            const bool forced =
                (nk >= sinkStart && nk < sinkEnd) ||
                (nk >= diag0 && nk < diag1);
            mask[nk] = (forced || smax[nk] >= thr) ? 1 : 0;
          }
          sycl::group_barrier(grp);

          // Compact BOTH active and dropped indices in one pass
          if (lid == 0) {
            int nAct = 0;
            int nDrp = 0;
            for (int nk = 0; nk < N; ++nk) {
              if (mask[nk]) {
                actPtr[listBase + nAct++] = static_cast<uint16_t>(nk);
              } else {
                drpPtr[listBase + nDrp++] = static_cast<uint16_t>(nk);
              }
            }
            actCnt[size_t(bh) * qTiles + qt] = nAct;
            drpCnt[size_t(bh) * qTiles + qt] = nDrp;
          }
        });
  });
}

// ---------------------------------------------------------------------------
// 2b. Compact active + drop lists from a precomputed uint8 mask (topk)
// ---------------------------------------------------------------------------
void compact_from_mask(
    const at::Tensor& maskBand,    // [BH, qn, N] uint8
    at::Tensor& activeIdx,
    at::Tensor& activeCount,
    at::Tensor& dropIdx,
    at::Tensor& dropCount,
    int BH, int qTiles, int qt0, int qn, int per, int N,
    int sinkStart, int sinkEnd, int sinkQTile0, int sinkQTile1,
    sycl::queue& queue) {
  const auto* mp = maskBand.data_ptr<uint8_t>();
  auto* actPtr = activeIdx.data_ptr<uint16_t>();
  auto* actCnt = activeCount.data_ptr<int32_t>();
  auto* drpPtr = dropIdx.data_ptr<uint16_t>();
  auto* drpCnt = dropCount.data_ptr<int32_t>();
  const int total = BH * qn;
  constexpr int WG = 64;
  const int groups = (total + WG - 1) / WG;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<SolCompactFromMaskKernel>(
        sycl::nd_range<1>(sycl::range<1>(size_t(groups) * WG),
                          sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) {
          const int idx = int(item.get_global_linear_id());
          if (idx >= total) return;
          const int bh = idx / qn;
          const int lqt = idx % qn;
          const int qt = qt0 + lqt;
          const size_t listBase = (size_t(bh) * qTiles + qt) * N;
          const bool isSinkQ = (qt >= sinkQTile0 && qt < sinkQTile1);
          const int qb0 = qt * per;
          const int qb1 = sycl::min(N, qb0 + per);
          const int diag0 = sycl::max(0, qb0 - 1);
          const int diag1 = sycl::min(N, qb1 + 1);
          const uint8_t* mrow = mp + size_t(idx) * N;

          int nAct = 0;
          int nDrp = 0;
          for (int nk = 0; nk < N; ++nk) {
            const uint8_t keep =
                (isSinkQ || (nk >= sinkStart && nk < sinkEnd) ||
                 (nk >= diag0 && nk < diag1) || (mrow[nk] != 0))
                    ? 1
                    : 0;
            if (keep) {
              actPtr[listBase + nAct++] = static_cast<uint16_t>(nk);
            } else {
              drpPtr[listBase + nDrp++] = static_cast<uint16_t>(nk);
            }
          }
          actCnt[size_t(bh) * qTiles + qt] = nAct;
          drpCnt[size_t(bh) * qTiles + qt] = nDrp;
        });
  });
}

// Helper: validate 4D [B, T, H, 128] bf16 tensor with 128-aligned strides
inline void check_strided_bthd(const at::Tensor& t, const char* name,
                               int B, int T, int H,
                               int64_t& batchStride128,
                               int64_t& tokStride128,
                               int64_t& headStride128) {
  TORCH_CHECK(t.device().is_xpu() && t.scalar_type() == at::kBFloat16,
              name, " must be bf16 XPU");
  TORCH_CHECK(t.dim() == 4 && t.size(0) == B && t.size(1) == T &&
                  t.size(2) == H && t.size(3) == 128,
              name, " shape mismatch");
  TORCH_CHECK(t.stride(3) == 1, name, " last dim must be contiguous");
  TORCH_CHECK(t.stride(1) % 128 == 0 && t.stride(2) % 128 == 0 &&
                  (B == 1 || t.stride(0) % 128 == 0),
              name, " token/head strides must be multiples of 128");
  batchStride128 = (B == 1) ? 0 : (t.stride(0) / 128);
  tokStride128 = t.stride(1) / 128;
  headStride128 = t.stride(2) / 128;
}

// ---------------------------------------------------------------------------
// 3. Core implementation writing directly into strided `out` (zero copies!)
// ---------------------------------------------------------------------------
at::Tensor forward_sol_bf16_impl(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    at::Tensor out,
    double tau, double topkRatio, double scale,
    int64_t sinkStart, int64_t sinkEnd,
    int64_t sinkQStart, int64_t sinkQEnd,
    int64_t headChunk) {
  TORCH_CHECK(q.dim() == 4 && q.size(3) == 128, "q must be [B, T, H, 128]");
  const int B = int(q.size(0));
  const int T = int(q.size(1));
  const int H = int(q.size(2));
  const int N = (T + 63) / 64;
  const int qTiles = (T + dg2v5::QGRP - 1) / dg2v5::QGRP;
  const int per = (N + qTiles - 1) / qTiles;
  const float sc = float(scale);
  TORCH_CHECK(N <= 65535, "Sequence too long for uint16 block index");

  int64_t qBS, qTS, qHS, kBS, kTS, kHS, vBS, vTS, vHS, oBS, oTS, oHS;
  check_strided_bthd(q, "q", B, T, H, qBS, qTS, qHS);
  check_strided_bthd(k, "k", B, T, H, kBS, kTS, kHS);
  check_strided_bthd(v, "v", B, T, H, vBS, vTS, vHS);
  check_strided_bthd(out, "out", B, T, H, oBS, oTS, oHS);
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device() &&
                  q.device() == out.device(),
              "q/k/v/out must share a device");

  auto& queue = c10::xpu::getCurrentXPUStream(q.device().index()).queue();
  TORCH_CHECK(queue.has_property<sycl::property::queue::in_order>(),
              "Sol sparse v2 requires an in-order XPU stream");

  const int chunkHeads = std::max(1, std::min(H, int(headChunk)));
  const int64_t qBytesPerChunk =
      int64_t(chunkHeads) * qTiles * dg2v5::QGRP * 128 * sizeof(bf16);
  const int64_t kvBytesPerChunk =
      int64_t(chunkHeads) * N * dg2v5::BN * 64 * 4;

  // Pure dense fast path (topkRatio >= 1.0): skip routing & pooled tail completely!
  if (topkRatio >= 1.0) {
    auto packed = at::empty({qBytesPerChunk + 2 * kvBytesPerChunk},
                            q.options().dtype(at::kByte));
    auto* base = packed.data_ptr<uint8_t>();
    const dg2v5::V5Scratch scratch{base, base + qBytesPerChunk,
                                   base + qBytesPerChunk + kvBytesPerChunk};
    const auto* qp = static_cast<const uint8_t*>(q.data_ptr());
    const auto* kp = static_cast<const uint8_t*>(k.data_ptr());
    const auto* vp = static_cast<const uint8_t*>(v.data_ptr());
    auto* op = static_cast<uint8_t*>(out.data_ptr());
    for (int b = 0; b < B; ++b) {
      dg2v5::runSdpV5<bf16>(
          qp + b * qBS * 256, kp + b * kBS * 256, vp + b * vBS * 256,
          nullptr, op + b * oBS * 256,
          T, T, H, qTS, qHS, kTS, kHS, vTS, vHS, oTS, oHS,
          sc, chunkHeads, queue, scratch);
    }
    return out;
  }

  // ---- Stage 1: block stats (bf16 centroids + log2(block_len)) ----
  auto qCentB = at::empty({B, H, N, 128}, q.options().dtype(at::kBFloat16));
  auto kCentB = at::empty({B, H, N, 128}, q.options().dtype(at::kBFloat16));
  auto vMeanB = at::empty({B, H, N, 128}, q.options().dtype(at::kBFloat16));
  auto log2Blen = at::empty({N}, q.options().dtype(at::kFloat));
  block_stats_v2(q, k, v, qCentB, kCentB, vMeanB, log2Blen,
                 B, T, H, N, qBS, qTS, qHS, kBS, kTS, kHS, vBS, vTS, vHS, queue);

  // ---- Stage 2: XMX bmm centroid scores + fused route & compact ----
  const int BH = B * H;
  const int s0 = std::max(0, std::min(N, int(sinkStart)));
  const int s1 = std::max(s0, std::min(N, int(sinkEnd)));
  const int sq0 = (sinkQEnd > sinkQStart)
                      ? std::max(0, std::min(qTiles, int(sinkQStart) / per))
                      : 0;
  const int sq1 = (sinkQEnd > sinkQStart)
                      ? std::max(sq0, std::min(qTiles, (int(sinkQEnd) + per - 1) / per))
                      : 0;
  const int qTileShift = (sq1 > sq0) ? sq0 : 0;

  auto activeIdx = at::empty({BH, qTiles, N}, q.options().dtype(at::kUInt16));
  auto activeCount = at::empty({BH, qTiles}, q.options().dtype(at::kInt));
  auto dropIdx = at::empty({BH, qTiles, N}, q.options().dtype(at::kUInt16));
  auto dropCount = at::empty({BH, qTiles}, q.options().dtype(at::kInt));

  auto qCentFlat = qCentB.view({BH, N, 128});
  auto kCentFlatT = kCentB.view({BH, N, 128}).transpose(1, 2);
  const int keep = (topkRatio > 0.0) ? std::max(1, int(double(N) * topkRatio)) : 0;
  constexpr int kRouteQChunk = 64;

  for (int qt0 = 0; qt0 < qTiles; qt0 += kRouteQChunk) {
    const int qn = std::min(kRouteQChunk, qTiles - qt0);
    const int rStart = qt0 * per;
    const int liveRows = std::min(qn * per, N - rStart);
    auto qSlice = qCentFlat.narrow(1, rStart, liveRows);
    auto scoresBand = at::bmm(qSlice, kCentFlatT);  // [BH, liveRows, N] bf16 on XMX!
    if (keep <= 0) {
      fused_route_and_compact_tau(
          scoresBand, activeIdx, activeCount, dropIdx, dropCount,
          BH, qTiles, qt0, qn, liveRows, per, N,
          sc, float(tau), s0, s1, sq0, sq1, queue);
    } else {
      const int nq = qn * per;
      at::Tensor bandF = scoresBand.to(at::kFloat).mul_(sc);
      if (nq > liveRows) {
        bandF = at::cat({bandF, at::full({BH, nq - liveRows, N}, -INFINITY, bandF.options())}, 1);
      }
      auto blockMax = std::get<0>(bandF.view({BH, qn, per, N}).max(2));
      auto thr = std::get<0>(blockMax.topk(keep, -1)).select(-1, keep - 1).unsqueeze(-1);
      auto maskBand = (blockMax >= thr).to(at::kByte).contiguous();
      compact_from_mask(maskBand, activeIdx, activeCount, dropIdx, dropCount,
                        BH, qTiles, qt0, qn, per, N, s0, s1, sq0, sq1, queue);
    }
  }
  // Free qCentB before allocating packed scratch buffers.
  qCentB = at::Tensor();
  qCentFlat = at::Tensor();
  kCentFlatT = at::Tensor();

  // Build per-head-chunk LPT workgroup order (heaviest activeCount first ->
  // eliminates sparse wave-tail GPU idle across all heads in the chunk).
  auto wgOrder = at::empty({B, H * qTiles}, q.options().dtype(at::kInt));
  auto actCntView = activeCount.view({B, H, qTiles});
  for (int b = 0; b < B; ++b) {
    for (int h0 = 0; h0 < H; h0 += chunkHeads) {
      const int hn = std::min(chunkHeads, H - h0);
      auto chunkCnt = actCntView.select(0, b).narrow(0, h0, hn).reshape({hn * qTiles});
      auto perm = std::get<1>(at::sort(chunkCnt, /*stable=*/true, /*dim=*/0, /*descending=*/true)).to(at::kInt);
      wgOrder.select(0, b).narrow(0, h0 * qTiles, hn * qTiles).copy_(perm);
    }
  }

  // ---- Stage 3: Packed attention + XMX DPAS8x8 pooled tail per head chunk ----
  auto rowStats = at::empty({B, H, T, 2}, q.options().dtype(at::kFloat));
  auto packed = at::empty({qBytesPerChunk + 2 * kvBytesPerChunk},
                          q.options().dtype(at::kByte));
  auto* base = packed.data_ptr<uint8_t>();
  const dg2v5::V5Scratch scratch{base, base + qBytesPerChunk,
                                 base + qBytesPerChunk + kvBytesPerChunk};

  const auto* qp = static_cast<const uint8_t*>(q.data_ptr());
  const auto* kp = static_cast<const uint8_t*>(k.data_ptr());
  const auto* vp = static_cast<const uint8_t*>(v.data_ptr());
  auto* op = static_cast<uint8_t*>(out.data_ptr());
  const auto* kcPtr = reinterpret_cast<const bf16*>(kCentB.data_ptr());
  const auto* vmPtr = reinterpret_cast<const bf16*>(vMeanB.data_ptr());
  const auto* lbPtr = log2Blen.data_ptr<float>();
  const auto* actPtr = activeIdx.data_ptr<uint16_t>();
  const auto* actCnt = activeCount.data_ptr<int32_t>();
  const auto* ordPtr = wgOrder.data_ptr<int32_t>();
  const auto* drpPtr = dropIdx.data_ptr<uint16_t>();
  const auto* drpCnt = dropCount.data_ptr<int32_t>();
  auto* rsPtr = rowStats.data_ptr<float>();

  for (int b = 0; b < B; ++b) {
    const size_t listBatchOff = size_t(b) * H * qTiles * N;
    const size_t cntBatchOff = size_t(b) * H * qTiles;
    const size_t centBatchOff = size_t(b) * H * N * 128;
    const size_t rsBatchOff = size_t(b) * H * T * 2;
    dg2v5::runSdpV5<bf16>(
        qp + b * qBS * 256, kp + b * kBS * 256, vp + b * vBS * 256,
        nullptr, op + b * oBS * 256,
        T, T, H, qTS, qHS, kTS, kHS, vTS, vHS, oTS, oHS,
        sc, chunkHeads, queue, scratch,
        actPtr + listBatchOff, actCnt + cntBatchOff,
        ordPtr + cntBatchOff,
        rsPtr + rsBatchOff,
        kcPtr + centBatchOff, vmPtr + centBatchOff, lbPtr,
        drpPtr + listBatchOff, drpCnt + cntBatchOff);
  }
  return out;
}

at::Tensor forward_sol_bf16(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    double tau, double topkRatio, double scale,
    int64_t sinkStart = 0, int64_t sinkEnd = 0,
    int64_t sinkQStart = 0, int64_t sinkQEnd = 0,
    int64_t headChunk = 7) {
  auto out = at::empty({q.size(0), q.size(1), q.size(2), 128},
                       q.options().dtype(at::kBFloat16));
  return forward_sol_bf16_impl(q, k, v, out, tau, topkRatio, scale,
                               sinkStart, sinkEnd, sinkQStart, sinkQEnd,
                               headChunk);
}

at::Tensor forward_sol_bf16_into(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    at::Tensor out,
    double tau, double topkRatio, double scale,
    int64_t sinkStart = 0, int64_t sinkEnd = 0,
    int64_t sinkQStart = 0, int64_t sinkQEnd = 0,
    int64_t headChunk = 7) {
  return forward_sol_bf16_impl(q, k, v, out, tau, topkRatio, scale,
                               sinkStart, sinkEnd, sinkQStart, sinkQEnd,
                               headChunk);
}

at::Tensor forward_dense_bf16(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    double scale = 0.08838834764831844, int64_t headChunk = 7) {
  auto out = at::empty({q.size(0), q.size(1), q.size(2), 128},
                       q.options().dtype(at::kBFloat16));
  return forward_sol_bf16_impl(q, k, v, out, 0.0, 1.0, scale,
                               0, 0, 0, 0, headChunk);
}

}  // namespace
}  // namespace omni_xpu_sol_attn_v2

TORCH_LIBRARY(omni_xpu_sol_attn_v2, m) {
  m.def("forward_sol_bf16(Tensor q, Tensor k, Tensor v, float tau, float topk_ratio, float scale, int sink_start=0, int sink_end=0, int sink_q_start=0, int sink_q_end=0, int head_chunk=7) -> Tensor");
  m.def("forward_sol_bf16_into(Tensor q, Tensor k, Tensor v, Tensor(a!) out, float tau, float topk_ratio, float scale, int sink_start=0, int sink_end=0, int sink_q_start=0, int sink_q_end=0, int head_chunk=7) -> Tensor(a!)");
  m.def("forward_dense_bf16(Tensor q, Tensor k, Tensor v, float scale=0.08838834764831844, int head_chunk=7) -> Tensor");
}

TORCH_LIBRARY_IMPL(omni_xpu_sol_attn_v2, XPU, m) {
  m.impl("forward_sol_bf16", &omni_xpu_sol_attn_v2::forward_sol_bf16);
  m.impl("forward_sol_bf16_into", &omni_xpu_sol_attn_v2::forward_sol_bf16_into);
  m.impl("forward_dense_bf16", &omni_xpu_sol_attn_v2::forward_dense_bf16);
}
