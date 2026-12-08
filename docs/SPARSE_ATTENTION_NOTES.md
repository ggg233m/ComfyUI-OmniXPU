# Sparse attention on DG2: what was tried, what held

Findings from porting MiniMax-H3 Sol-Attn sparse attention to an Arc A770
(DG2 / Xe-HPG). The numbers come from a specific run and will drift with the
model and the driver; the conclusions about where the time goes and what does
not respond to tuning are the part worth keeping.

> **These notes can go stale. The code is authoritative.** Timings and kernel
> names were measured on one machine in December 2026 and will not reproduce
> exactly. Before acting on a specific figure, check it against a current run;
> before acting on a claim about how the kernel behaves, check
> `sol_attn_dg2/sol_sparse_v2.cpp` and `adapters/sparse_attention.py`. What is
> least likely to change is why the failed attempts failed - the ALU/XMX stall
> pattern is a property of the architecture, not of this revision.

## Where the time actually goes

VTune over one 5-step generation (1724.6 s of GPU time):

| Kernel | Time | Share |
|---|---:|---:|
| `runSdpV4` dense | 641.9 s | 37.2% |
| `runSdpV4` sparse | 625.4 s | 36.3% |
| attention subtotal | **~73%** | |
| `gemm_kernel` (everything else) | 177.3 s | 10.5% |
| `SolPooledTailKernel` | 52.4 s | 3.0% |

The two `runSdpV4` rows sum to 1267 s against a 1724.6 s total, so the "73%"
is the source report's rounded figure rather than the exact quotient; the
per-kernel times are the ones to trust.

Attention dominates, so it is where tuning effort naturally goes. Inside the
kernel:

```
XVE Active 40.3%   Stalled 58.8%   Idle 0.9%
ALU 32.1%          XMX 20.9%       Send 1.8%
```

ALU and XMX are comparable and each waits on the other. `Send` at 1.8% says
memory access is not the limit. This is the shape of attention on DG2, not a
bug to fix.

## Six optimisation attempts that failed

| Attempt | Hypothesis | Result |
|---|---|---|
| SLM K-only (32 to 16 KB) | Double occupancy from 50% to 100% | **44% slower** |
| BN=32 tiles | Smaller tile, full occupancy | **48% slower** |
| Drop the barrier-safe pattern | Fewer synchronisations | **1.9x slower** |
| Hoist ALU address arithmetic | Relieve ALU0 | no change |
| `HEAD_CHUNK` 7 to 4 | Less VRAM | 18% slower |
| `TAIL_QUERY_ROWS` 32/16 | More pooled-tail parallelism | no significant change |

Four of the six regressed and two were neutral; none helped. Both attempts that
explicitly targeted occupancy made it markedly slower, and a third that changed
the barrier structure to reduce synchronisation was the worst of all. The stall
sits in the dependency chain **inside one work-group**, not in having too few
work-groups, so adding more work-groups cannot help.

The one change that did help was folding V, worth ~13%.

## The kernel is a modification, not a rewrite

The shipped kernel derives from the upstream dense DG2 attention kernel
(`flash.attn.b.mha.dg2.dpas4.h`, ~1067 lines) rather than replacing it. Four
changes carry the sparse path:

1. Extra arguments: `routes`, `rowStats`, `headOffset`.
2. Skip unselected blocks, barrier-safe (see below).
3. Emit per-row softmax `(max, sum)` from the epilogue, so the unselected tail
   can be approximated by pooling instead of computed.
4. Batch by head via `headOffset`, which halves the packed buffer from 838 MB
   to 419 MB.

Deriving from the dense kernel is what keeps the numbers identical on the
blocks that are not skipped. A from-scratch sparse kernel was written first and
abandoned: it never matched bit for bit.

## The barrier-safe pattern is not optional

Skipping unselected blocks looks like it should be a plain `continue`. It is
not: the barriers around the staging and compute phases must execute
unconditionally, or the remaining work-groups deadlock against the skipped ones.

| Form | Time |
|---|---:|
| Bare `continue` | 486 ms |
| Barrier inside the branch | 486 ms |
| **Barrier-safe (unconditional barriers, guarded bodies)** | **252 ms** |

Guarding the work rather than the synchronisation is what makes skipping pay.

## Sink handling decides whether the output is usable

The routing rules are not tuning knobs. Each one exists because its absence
produces a specific, visible defect:

| Rule | Purpose | Without it |
|---|---|---|
| `sink_blocks` | Conditioning rows (text, audio, reference) stay exact for every query | **Drift, progressively blurrier** |
| `sink_q` | Some query blocks attend all keys | Target audio corrupted |
| Diagonal +/-1 blocks | Each block sees its own neighbourhood | Detail loss |

`sink_blocks` matters most on Ref2VA models: the reference rows *are* the
conditioning, and routing them away ruins the whole clip. A run that produces
slowly degrading video is almost always missing this, not mis-tuned.

## INT8 carriers were a dead end here

DG2's DPAS operates on bf16. Quantising to INT8 and dequantising back still
leaves the kernel running bf16, so the conversion is pure overhead:

| Path | Speed |
|---|---:|
| INT8 carrier | 0.80x |
| bf16 native | **2.19x** |

The conversion is not free even when it looks small: quantising costs 103 ms and
dequantising 24 ms per pass, and the kernel then runs bf16 anyway. Carrying
INT8 would only pay if DG2's DPAS consumed INT8 directly, which it does not.

Local kernel at T=34170, H=14, D=128: dense 281.8 ms, sparse 128.2 ms.

End to end the gain is much smaller than the kernel ratio suggests - about 8%
on a real 5-step run (1447 s against an estimated 1635 s), because attention is
only part of each step and the dense steps remain dense.

## Things that look like problems but are not

**`quant_format=None`.** Layers without quantisation skip the INT8 path by
design. On H3 these are the bf16 islands such as `video_patch_proj` (~1.7 GiB).
It is not a fallback that failed.

**`19995MB Staged`.** That is the INT8 file size. Dequantised to bf16 the same
model would be ~37.5 GiB, so the number confirms quantisation is in effect.

**No CUDA graph on XPU.** `comfy/model_prefetch.py` gates graph capture on
`is_device_cuda(device)`, which is false for XPU, and the AIMDO memory compiler
reports itself unsupported on XPU. Measured cost of the missing graph: kernel
launch is 26 s out of 2196 s (1.2%). The 1595 s (71.3%) spent in
`zeEventHostSynchronize` is waiting for the GPU to finish, which a graph would
not remove.

**LoRA cannot be pre-merged.** Pre-merging `up @ down` for 416 tensors needs
`[21504, 5376]` per layer across ~250 layers - roughly 53.8 GB, which does not
fit on a 16 GB card. The 591.5 MiB of LoRA weights get re-applied instead.

**A CUDA build of the same kernel cannot be made to work.** Three independent
blockers, not one: the installed torch is `2.15.0+xpu` so
`torch.cuda.is_available()` is false; the `_C.abi3.pyd` is a CUDA binary and
calls `mark_unavailable` when it registers; and its
`min_compute_capability=(8,0)` check rejects Xe-HPG regardless. Porting means
recompiling against XPU, not relaxing a version check.

## Eight bugs worth remembering

| Symptom | Cause | Fix |
|---|---|---|
| `DEVICE_LOST` | `alpha=nullptr` while the kernel reads it unconditionally | pass an all-ones buffer |
| Wrong cosine similarity | Routes aligned for RPT=8, but T<=1024 takes a fused RPT=4 path | treat `routes == nullptr` as the fused case |
| `'list' object has no attribute 'device'` | kjnodes wraps `h` in a list | unwrap at entry |
| `q/k/v must share a shape` | `v` not viewed as 3D | `v.view(n, heads, head_dim)` |
| `q/k/v must be contiguous` | RoPE returns a view | `.contiguous()` |
| **Blurry output** | Sink rules not implemented at all | force `sink_blocks`, `sink_q`, diagonal |
| **Sparse slower than dense** | `sink_q` block index used as a `qTile`, inflating it 4x | divide by `per` |
| Cannot overlap with prefetch | Three `queue.wait()` calls | drop them; same stream is already ordered |

The last two are the instructive ones. A missing sink rule produces plausible
but wrong output rather than an error, and an off-by-scale index produces a
*slower* kernel rather than a wrong result - both are easy to misread as
"sparse attention does not pay off here".

## What not to spend time on

- **Kernel-level tuning.** Six attempts, none of which helped and four of which
  regressed, including both occupancy experiments. The kernel is at the
  architecture's limit for this shape.
- **CUDA graph capture.** Not available on XPU, and launch overhead is 1.2%.
- **Pre-merging LoRA.** Needs ~53.8 GB.

The remaining levers are workflow-level (when sparse starts, which blocks stay
dense) and they trade quality for time:

| Lever | Gain | Cost |
|---|---:|---|
| `start_percent` 0.2 to 0.1 | ~62 s | weakens structure formation early in sampling |
| Encoder quant to Q4_K_M | ~75 s net | 20 GB download, and the smaller resident set can page |
| Eliminating LoRA recompute | ~81 s | needs 53.8 GB VRAM, not possible |

## Deliberately not implemented

The DG2 port covers what the H3 workflow actually uses. These paths exist
upstream and are absent here, so do not assume they work:

| Feature | Why it is absent | Impact |
|---|---|---|
| `token_aug` | The extra 256 tokens would need the exact path; that is 0.3% of tokens | negligible |
| `key_bias` | The workflow never passes it | none today |
| `coarse_gate` (VSA) | The workflow selects `sol-attn`, not `vsa` | none today |
| `start_percent=0.0` | Saves 125 s but damages structure formation | rejected on quality |

A workflow that switches to VSA, or passes `key_bias`, will silently lose that
behaviour rather than error.
