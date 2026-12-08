# ComfyUI on Intel Arc A770 — installation and tuning notes

> **These notes can go stale. The code is authoritative.** The patch list,
> environment variables and measured timings below describe one working setup.
> If a variable name, default or patch line number disagrees with the source,
> the source is right - see `docs/patches/` for the exact diffs and `config.py`
> for the current defaults. Re-measure §6b on your own hardware before relying
> on those numbers.

This is the distribution guide for the two custom nodes plus the ComfyUI core
patches used on this machine. Everything here is measured on an Arc A770 (DG2,
16 GB) running Windows with `torch 2.15.0+xpu`.

---

## 1. What is in this package

| Component | Repository | What it does |
|---|---|---|
| **ComfyUI-OmniXPU** | `ggg233m/ComfyUI-OmniXPU` | XPU attention kernels, sparse attention, memory management |
| **ComfyUI-GGUF-XPU** | `ggg233m/ComfyUI-GGUF-XPU` | GGUF quantization with native SYCL dequantization |
| **Core patches** | `patches/*.patch` | Six small changes to ComfyUI itself (see §4) |

Upstream lineage:

```
ComfyUI            ← Comfy-Org/ComfyUI
ComfyUI-OmniXPU    ← Blackwood416/ComfyUI-OmniXPU
ComfyUI-GGUF-XPU   ← xiangyuT/ComfyUI-GGUF-XPU
```

---

## 2. Requirements

| Item | Version | Notes |
|---|---|---|
| ComfyUI | v0.47.0 | Core patches were generated against v0.47.0 (237920dcc) |
| Python | 3.13 | Bundled portable build works |
| torch | 2.15.0+xpu | Intel's XPU wheel; the CUDA wheel will not load these kernels |
| comfy-kitchen | >= 0.2.40 | OmniXPU grafts its XPU backend onto this |
| comfy-aimdo | >= 0.6.0 | Provides VBAR / DynamicVRAM |
| oneAPI compiler | 2026.0 | **Only needed to rebuild the .pyd files.** Prebuilt binaries ship in both repos. |

Both plugins degrade gracefully: if a kernel will not load, the affected path
falls back to plain PyTorch rather than failing the graph.

---

## 3. Installation

```powershell
cd ComfyUI\custom_nodes

git clone https://github.com/ggg233m/ComfyUI-OmniXPU.git
git clone https://github.com/ggg233m/ComfyUI-GGUF-XPU.git

# Optional: keep the upstream remotes for later merges
cd ComfyUI-OmniXPU
git remote add upstream https://github.com/Blackwood416/ComfyUI-OmniXPU.git
cd ../ComfyUI-GGUF-XPU
git remote add upstream https://github.com/xiangyuT/ComfyUI-GGUF-XPU.git
```

Then apply the core patches (`patches/`), see §4.

---

## 4. Core patches

Seven changes to ComfyUI itself. They are **not** injectable: they sit inside
functions ComfyUI calls directly, and wrapping them from a custom node would
either copy hundreds of lines or break on the next upstream change.

| # | File | What it fixes | Default |
|---|---|---|---|
| ② | `comfy/ops.py` | `transfer_stream` for VBAR | always on |
| ③ | `comfy/text_encoders/llama.py` | fused causal attention | always on |
| ⑤ | `comfy/model_management.py` | TE residency cap | env, off by default |
| ⑥ | `comfy/sd.py` | H3 fixed VRAM budget | env, off by default |
| ⑦ | `comfy/sd1_clip.py` | TE compute dtype | env, off by default |
| ⑧ | `comfy/ldm/minimax/model.py` | H3 prefetch `after_block` hook | always on |
| ⑨ | `comfy/model_patcher.py` | reuse the file mapping when restoring CPU weights | H3 fixed budget only |

> **The SDPA query-chunking fix is not in this list.** It lives in
> `ComfyUI-OmniXPU/adapters/attention.py` and is injected at startup, because
> it only affects XPU and ComfyUI never needs to know about it. That keeps one
> more file out of the patch set.

### Baseline: ComfyUI v0.47.0

```
ComfyUI v0.47.0 (237920dcc) + patches/  →  verified working
```

The patches were generated against **v0.47.0** and contain only additions -
no upstream code is removed. Total diff: **+87 / -11 lines** across seven files.

Applying them to a **newer** ComfyUI may fail on context; each patch is small
enough to port by hand. Applying them to **v0.44.2** will fail on every one,
because upstream rewrote the surrounding code between those releases.

| Patch | Size | Lines | What to port if it fails |
|---|---|---:|---|
| ② | 2.5 KB | +10 -4 | the `transfer_stream` keyword, the early return in `ensure_offload_stream`, and the `group_faults` dict conversion |
| ③ | 4.0 KB | +18 -2 | `use_fused_causal` in `Llama2_.forward` and the `is_causal` plumbing through `Attention.forward` |
| ⑤ | 2.2 KB | +25 -0 | the `COMFY_TE_VRAM_CAP_GB` block and the `h3_fixed_vram` clamp in `load_models_gpu` |
| ⑥ | 1.8 KB | +13 -2 | the `h3_fixed_vram` block in `load_diffusion_model_state_dict` |
| ⑦ | 2.8 KB | +13 -3 | the `COMFY_TE_COMPUTE_DTYPE` constant and the three `out_dtype` call sites |
| ⑧ | 1.2 KB | +3 -0 | the `after_block` lookup and its per-block call in `_run_blocks` |
| ⑨ | 1.0 KB | +5 -0 | the `h3_fixed_vram` branch in `patch_weight_to_device`'s lowvram loop |

### Applying

```powershell
cd ComfyUI
git checkout 237920dcc            # v0.47.0
git apply --check ./patches/*.patch   # dry run
git apply ./patches/*.patch
```

Verify afterwards - the SDPA chunking should be present even though no patch
touched `attention.py`, because the plugin injects it:

```powershell
python -c "from comfy.ldm.modules import attention; print(hasattr(attention.attention_pytorch, '__omnixpu_sdpa_chunk_original__'))"
# True after ComfyUI has loaded ComfyUI-OmniXPU once
```

## 4b. What you lose without the patches

The two plugins work on their own, but five of the optimizations live in
ComfyUI itself. This is what changes if you install only the plugins.

| Patch | What it provides | Without it |
|---|---|---|
| ② `transfer_stream` | VBAR weight transfer on a caller-supplied stream | Prefetch cannot overlap with compute; weight staging serialises |
| ③ `fused causal` | SDPA's internal causal handling instead of a materialised S×S mask | Text encoder allocates an extra S×S matrix per prefill |
| ⑤ `COMFY_TE_VRAM_CAP_GB` | Cap the resident part of a text encoder | **A 14.6 GB GGUF encoder fills the card and OOMs during the first MLP** |
| ⑥ `COMFY_H3_FIXED_VRAM_GIB` | Fixed weight budget for MiniMax-H3 | Long H3 sequences have no VRAM ceiling |
| ⑦ `COMFY_TE_COMPUTE_DTYPE` | Text-encoder compute precision override | Encoder activations stay fp32, doubling the peak |
| ⑧ H3 `after_block` hook | Gives OmniXPU a call point after each block computes | GPU prefetch never starts: `submitted=0` while `RAM read-ahead` still reports GBs |
| ⑨ mapping reuse | Keeps the mmap when a hot layer is restored to CPU under a fixed H3 budget | Every hot layer keeps a duplicate anonymous copy of its weights in RAM |

Only ⑤ and ⑥ are correctness issues; ②③⑦⑧ are performance. ⑧ is subtle: without it the prefetch pipeline silently runs with zero GPU submissions.

### The one setting that matters without patches

`OMNIXPU_XPU_MEMORY_FRACTION=0` ships **in the plugin**, not in a patch. It
stops the allocator from pinning a hard 15.40 GiB ceiling, so a request that
does not fit spills into shared memory instead of raising OOM:

```bat
set OMNIXPU_XPU_MEMORY_FRACTION=0
```

With that set, a plugin-only install will finish rather than crash - but every
spill crosses PCIe, so expect a large slowdown. The patches are what let the
encoder stay on the card.

### Why these are not folded into the plugins

③⑤⑦ rewrite generic text-encoder code paths in ComfyUI
(`llama.py`, `model_management.py`, `sd1_clip.py`). They apply to every
`TEModel`/`ClipModel`/`SDClipModel`, not just GGUF-quantized ones, so folding
them into ComfyUI-GGUF would mean the plugin wrapping ComfyUI internals for all
models. Keeping them as patches keeps the plugin's scope honest.

---

## 5. Environment variables

Everything below is **off by default** unless the Default column says otherwise.
Set them in your launcher `.bat` before starting ComfyUI.

### 5.1 Memory (the ones that matter on 16 GB)

| Variable | Default | Effect |
|---|---|---|
| `COMFY_TE_VRAM_CAP_GB` | `0` (off) | Cap how much of a text encoder stays resident. The rest streams per block. |
| `COMFY_H3_FIXED_VRAM_GIB` | `0` (off) | Fixed weight budget for MiniMax-H3; remaining weights stream from CPU. XPU only. |
| `COMFY_TE_COMPUTE_DTYPE` | `float32` | Text-encoder compute precision. `bfloat16` roughly halves the peak. **Spell it out** - `bf16` silently falls back to float32. |
| `OMNIXPU_H3_SLICED_QKV` | `1` (on) | Project Q/K/V one head group at a time. Saves ~4.2 GiB peak at 118k tokens. |
| `OMNIXPU_H3_CHUNKED_MLP` | `1` (on) | Walk the H3 MLP in token chunks so the 2×ffn activation never exists whole. Also hoists the weight cast to once per block. |
| `OMNIXPU_H3_MLP_CHUNK_MIB` | `512` | Bytes of activation per MLP chunk; floored at 64 and aligned to 1024 rows |
| `OMNIXPU_H3_PRE_SAMPLE_TRIM` | `1` (on) | Before the first H3 forward, evict inactive VBARs and trim H3's tail so pass 2 fits in local VRAM. `0` disables. |
| `OMNIXPU_XPU_RAM_STAGING` | `0` (off) | Stage weights in pinned host memory. On by default in older builds; it inflates the working set enough to page on a 32 GB machine. |

Suggested values for a 16 GB card running a 32B GGUF encoder:

```bat
set COMFY_TE_VRAM_CAP_GB=10
set COMFY_TE_COMPUTE_DTYPE=bfloat16
```

On 24 GB or more you do not need any of these.

#### Why 10 and not 12

The cap trades resident weights against activation headroom, and the encoder is
limited by the latter. Measured on an A770 with a 14,658 MB GGUF text encoder
(Qwen3-VL-32B, 8,640 tokens):

| Cap | Weights resident | Offloaded | Free for activations | Encoder time |
|---:|---:|---:|---:|---:|
| 12 GB | 12,206 MB | 992 MB | 1,370 MB | 301.6 s |
| **10 GB** | **9,866 MB** | **3,265 MB** | **3,737 MB** | **159.0 s** |
| 9 GB | 8,842 MB | 4,288 MB | 4,791 MB | ~159 s |

Going from 12 to 10 nearly halves the encoder pass because activations stop
spilling into shared memory. Dropping to 9 buys nothing more - 3.7 GB of
headroom is already enough - while offloading another gigabyte of weights. That
makes 10 the knee of the curve.

Note that the extra offload costs nothing measurable: 4,288 MB at cap 9 runs at
the same speed as 3,265 MB at cap 10, so the transfers are fully hidden behind
compute. The limit is activation space, not PCIe.

### 5.2 Sparse attention

| Variable | Default | Effect |
|---|---|---|
| `OMNIXPU_SPARSE_ATTENTION` | `1` (on) | Enable the sparse adapter at all |
| `OMNIXPU_H3_SLICED_QKV_MIN_TOKENS` | `16384` | Below this, use the un-sliced QKV path |
| `OMNIXPU_H3_SLICED_QKV_HEADS` | `14` | Heads per slice |
| `OMNIXPU_SOL_HEAD_CHUNK` | auto | Kernel head chunk (7 when sliced) |
| `OMNIXPU_DENSE_V2` | `1` (on) | Use the v2 dense kernel |
| `OMNIXPU_SOL_V2` | `1` (on) | Use the v2 sparse kernel |
| `OMNIXPU_DG2_CONVROT_FUSED` | `1` (on) | Fused ConvRot quantization |

### 5.3 Prefetch

| Variable | Default | Effect |
|---|---|---|
| `OMNIXPU_H3_SAMPLING_PREFETCH` | `1` (on) | Block lookahead prefetch |
| `OMNIXPU_H3_LOOKAHEAD` | `0` (off) | Enable the two-stream block prefetch (needs patch ⑧) |
| `OMNIXPU_H3_ACTIVATION_HEADROOM_MIB` | `512` | VRAM to leave for the current block's activations; valid 128-512, lower prefetches harder |
| `OMNIXPU_H3_PREFETCH_AFTER_COMPUTE` | `1` (on) | Submit the next block after the current one is queued (needs patch ⑧) |
| `OMNIXPU_H3_EVENT_RELEASE` | `0` (off) | Release events eagerly |
| `OMNIXPU_H3_CAST_RECLAIM_MIB` | `128` | Release cast buffers above this size at a forward boundary; `0` disables |

### 5.4 GGUF

| Variable | Default | Effect |
|---|---|---|
| `COMFYUI_GGUF_BACKEND` | `auto` | `auto` / `xpu` / `kitchen` / `torch` |
| `COMFYUI_GGUF_XPU_SYCL` | `1` (on) | Native SYCL dequantization |
| `COMFYUI_GGUF_H3_REF_CACHE` | `1` (on) | Cache reference conditioning between passes |
| `COMFYUI_GGUF_TE_RESIDENCY_OPT` | `1` (on) | Optimize encoder residency |

### 5.5 Backend selection

| Variable | Default | Effect |
|---|---|---|
| `OMNI_ATTN_BACKEND` | `torch` on Windows | `esimd` enables the DG2 kernels; `torch` forces plain SDPA |
| `OMNIXPU_ENABLE` | `1` (on) | Master switch for all OmniXPU patches |
| `OMNIXPU_ATTENTION` | `1` (on) | Attention adapter only |

> **Note on `OMNI_ATTN_BACKEND`:** on Windows the default is `torch`. The DG2
> kernels only engage when you set `esimd`. This is deliberate - the kernels are
> faster only for certain sequence lengths, and `adapters/attention.py` already
> routes short sequences back to torch SDPA.

---

## 6. Feature behaviour by hardware

| Feature | A770 / DG2 | Other Intel GPU | NVIDIA / AMD |
|---|---|---|---|
| SDPA query chunking (①) | on | on | on when fp32 slab > 2.5 GiB |
| `is_causal` fusion (③) | on | on | on (falls back if Flash/Sage active) |
| DG2 sparse kernels | on | no (no `.pyd` for the arch) | no |
| SYCL GGUF dequant | AOT build | SPIR-V build (JIT, ~0.6 s once) | no |
| Sliced QKV | on | on | on |
| H3 fixed VRAM (⑥) | XPU only | XPU only | no-op |

Nothing here is A770-exclusive in a way that degrades other hardware: every
optimization is either gated by a runtime condition or off by default.

---

## 6b. Measured performance

Arc A770 16 GB, Windows, torch 2.15.0+xpu, MiniMax-H3 with a 227-frame
reference video, `sol-attn` at `tau=1.2`, `sink_conditioning=exact_kv_precise`,
`dense_blocks="0-2,-1"`.

### Per-step timings

| Pass | Tokens | Steps | Sparse steps | Dense step | Wall clock |
|---|---:|---:|---|---|---:|
| Pass 1 | 83,114 | 5 | 120-133 s | 170 s | 17:24 |
| Pass 2 | 119,966 | 4 | 226-241 s | 614 s | 21:47 |

Both passes in one prompt: **50:21**, no OOM.

The numbers above are with the chunked MLP, fused SwiGLU, sliced QKV and the
pre-sample trim all enabled. Earlier runs of the same workflow, before pass 2
learned to evict the previous pass's VBAR, took 52:08; the regression that
motivated the trim was worse still, at 517-650 s per pass-2 step once activations
started paging over PCIe.

The dense steps are the ones outside the `start_percent`/`end_percent` window.
With `shift_video=6.0` the window maps to `sigma_end=0.400` at
`end_percent=0.9`, so a final step at `sigma=0.167` runs dense by design - that
is the 614 s entry. Raise `end_percent` to 0.98 if you want it sparse instead.

### What the sparse path buys

```
dense  170 s/step   (83,114 tokens)
sparse 120-133 s/step
       -> ~1.3-1.4x on pass 1
```

The gap narrows as the sequence grows: at 119,966 tokens pass 2 spends 614 s on
its dense step against 226-241 s on the sparse ones, because attention is a
larger share of the block and the sparse window covers fewer of it.

### Why pass 2 needed its own trim

Entering pass 2 used to leave the previous pass's high-watermark H3 VBAR plus the
VAE's VBAR resident, so pass 2's larger activation pool pushed 0.8-2 GiB into
WDDM Shared memory and paged over PCIe every step. The symptom is a Copy engine
pinned at 95-165% with the compute engine still at ~100%, and a per-step time
that doubles. `OMNIXPU_H3_PRE_SAMPLE_TRIM` frees every non-H3 VBAR on the device
- including the VAE, which is no longer in `current_loaded_models` by then and so
was missed by the older scan - and trims H3's own tail from the larger of AIMDO's
deficit, the DXGI local/nonlocal reading, and physical free space.

Measured on the same workflow: 2,050 MiB of Shared memory and 253-641 s/step
before, 144 MiB and 226-614 s/step after.

### Encoder residency

With `COMFY_TE_VRAM_CAP_GB=12` on a 14,658 MB encoder:

```
Capping text-encoder VRAM residency: 12832 MB -> 12288 MB
loaded partially; 12288.00 MB usable, 12181.75 MB loaded, 992.19 MB offloaded
VRAM after load: 12,206 MB allocated, 1,529 MB free
```

Without the cap the same encoder leaves 956 MB free and OOMs on the first MLP
(728 MB request, 279 MB available).

### Encoder load time

~85-90 s for the 14.6 GB GGUF encoder, dominated by dequantization and the
partial load. This is inherent to the model size, not a regression.

---

## 7. Verification

If a run is slower than the numbers in §6b, or a model or kernel will not load,
`docs/TROUBLESHOOTING.md` walks the same symptoms from counter to cause -
paging versus a slow kernel, watermark spam, the 2.7 s first-call stall, and the
tree-loading traps.

`docs/SPARSE_ATTENTION_NOTES.md` records what the sparse attention kernel costs
and why: where the GPU time goes, six optimisation attempts that regressed and
the reason they could not have helped, and the routing rules whose absence
produces blurry output rather than an error.

After starting ComfyUI, check:

```powershell
# Should list exact_kv_precise and hide vsa
curl http://127.0.0.1:8188/object_info/BlockSparseAttention
```

Expected in the log:

```
[OmniXPU] sparse_attention_adapter: applied
[OmniXPU] DG2 sparse attention: 118576 tokens
[OmniXPU] H3 sliced QKV attention (sparse): heads=56 group=14 seq=118576 hc=7
ComfyUI-GGUF: loaded native SYCL GGUF dequant (gguf_dequant_xpu_dg2.pyd)
```

If you see `DG2 producer declined` instead, the kernel did not load - check that
`sol_attn_dg2/sol_sparse_dg2_v2.pyd` exists and matches your torch build.

---

## 8. Rebuilding the kernels

Only needed if you change the C++ sources or your torch version.

```powershell
cd ComfyUI-OmniXPU\sol_attn_dg2
build_v2.bat

cd ..\..\ComfyUI-GGUF-XPU\xpu_dequant
build_xpu_dequant.bat
```

Both scripts expect oneAPI 2026.0 at `D:\Program Files (x86)\Intel\oneAPI`.
Edit the path at the top if yours differs.

The GGUF build produces two variants:

- `gguf_dequant_xpu_dg2.pyd` — AOT for Xe-HPG, starts in ~9 ms, DG2 only
- `gguf_dequant_xpu_spir64.pyd` — plain SPIR-V, JIT-compiles on first call
  (~590 ms once, then identical), runs on any Intel GPU

`dequant.py` prefers the AOT build on Arc A-series and falls back to SPIR-V
elsewhere. Both are committed so a clone works without a compiler.
