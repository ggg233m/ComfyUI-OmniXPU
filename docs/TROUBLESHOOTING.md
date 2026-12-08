# Troubleshooting Intel Arc / XPU ComfyUI

Field notes from bringing MiniMax-H3 up on a 16 GB Arc A770. Each entry is a
symptom that looks like one thing and turns out to be another, with the command
that tells them apart. Read the symptom first; the diagnosis is usually one
measurement away.

> **These notes can go stale. The code is authoritative.** Symptoms and the
> counters that distinguish them change slowly; exact log wording, environment
> variable names, file paths and thresholds do not. If a command here disagrees
> with the source, the source is right - check
> `adapters/sampling_prefetch.py`, `adapters/sparse_attention.py`,
> `adapters/minimax_compat.py` and `config.py` before trusting a name in this
> document.

## Measure before changing anything

Two counters separate almost every case below:

```powershell
# Local VRAM in use vs the driver's budget, and what spilled to Shared memory.
Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage'

# Which engines are busy. Compute pegged at ~100% is healthy; a Copy engine
# above ~90% while compute sits at ~100% means paging, not compute.
Get-Counter '\GPU Engine(*)\Utilization Percentage'
```

A step that takes twice as long with the compute engine still at 100% is not a
slow kernel. It is the GPU waiting on PCIe, and the copy counter is the proof.

---

## Pass 2 is much slower than pass 1

**Symptom.** Pass 1 runs at ~250 s/step, pass 2 at 500-650 s/step on the same
model. Power draw drops even though the compute engine reads ~100%.

**Diagnosis.** Entering pass 2 leaves the previous pass's high-watermark VBAR
plus the VAE's VBAR resident. Pass 2's larger activation pool does not fit on
top, so Windows spills 0.8-2 GiB into WDDM Shared memory and pages over PCIe
every step.

```powershell
# Shared memory above ~500 MiB during sampling is the tell.
Get-Counter '\GPU Adapter Memory(*)\Shared Usage'
```

**Fix.** `OMNIXPU_H3_PRE_SAMPLE_TRIM` (on by default) frees every non-H3 VBAR
before the first H3 forward and trims H3's own tail. Two details matter:

- The VAE is **not** in `current_loaded_models` by then, so scanning only that
  set misses it. The adapter also walks `comfy_aimdo.model_vbar._live_vbars`.
- The trim has to leave enough H3 resident. Trimming too hard lowers the VBAR
  watermark below what the model actually needs, which produces a different
  failure (see the next entry).

**Measured.** 2,050 MiB Shared and 253-641 s/step before; 144 MiB and
226-614 s/step after.

---

## `Resident page N is ABOVE watermark M` spam

**Symptom.** Thousands of `aimdo: model-vbar.c:308:WARNING` lines, and the step
time roughly doubles.

**What it means.** A page beyond the watermark is resident. That is normal for
one or two pages during a transition. Continuous spam means the watermark has
been set far below the working set, so every block faults and remaps from host
memory.

```powershell
# Watermark in pages (32 MiB each) and how far above it the resident pages sit.
Select-String -Path <log> -Pattern 'ABOVE watermark'
```

Do not read the page number as a byte count. `Resident page 531` means index
531, not "531 pages above". Seventeen warnings covering indices 531-547 is
544 MiB of excess, not 17 GiB.

**Fix.** If the spam started after a manual `free_memory()`, you trimmed too
much. Leave the watermark above the model's real working set; the pre-sample
trim already computes this from AIMDO's deficit and the DXGI reading.

---

## The first dequantize call takes 2.7 seconds

**Symptom.** `ComfyUI-GGUF: loaded native SYCL GGUF dequant (...)` is followed by
a 2.7 s stall on the first tensor.

**Diagnosis.** The SPIR-V build JIT-compiles its kernel on first use. The AOT
builds (dg2, bmg) do not. Check which build loaded:

```
loaded native SYCL GGUF dequant (gguf_dequant_xpu_dg2.pyd, built for ...)
                                      ^^^^ this is the AOT build, ~9 ms
```

**What does not help.** Intel's driver cache
(`%LOCALAPPDATA%\NEO\neo_compiler_cache`) does **not** cover the SPIR-V JIT
path. Measured: three fresh processes with that cache fully populated still
spent 2705 / 2714 / 2765 ms, and the cache directory did not grow by a byte.
It caches the `spir64_gen` AOT images, which is why a wrong-architecture AOT
build starts in 9 ms after its first run.

**What does help.**

```bat
set SYCL_CACHE_PERSISTENT=1
set SYCL_CACHE_DIR=G:\sycl_cache
```

Second process then reports ~9 ms. These must be set **before ComfyUI starts** -
the SYCL runtime reads them once while creating the XPU context during
`import torch`. Setting them from inside a custom node looks right and silently
does nothing. Measured both ways:

| When the env var is set | First call |
|---|---:|
| Before `import torch` | 9.3-9.7 ms |
| After torch + XPU init | 2704-2709 ms |

---

## A kernel built for one torch version on another

**Symptom.** You expect a load failure after upgrading torch; the kernel loads
and runs instead.

**Diagnosis.** The binding is real but narrow. All shipped builds import the
same 134 symbols from `torch_cpu.dll`, `c10.dll`, `c10_xpu.dll` and
`sycl9.dll` - ATen's core C++ surface, which upstream keeps stable across minor
releases. Measured: a kernel compiled against torch 2.15.0 loads and executes
correctly on 2.13.0+xpu.

**When it does break.** A larger ATen change, a different `_MSC_VER`, or an
`_ITERATOR_DEBUG_LEVEL` mismatch between debug and release. The startup log
prints both sides so you do not have to guess:

```
loaded native SYCL GGUF dequant (gguf_dequant_xpu_dg2.pyd,
  built for torch 2.15.0 msvc=1944 stl_debug=0; running torch 2.15.0+xpu)
```

A stale build that fails to load is reported before the fallback succeeds:

```
ComfyUI-GGUF: fell back after gguf_dequant_xpu_dg2.pyd: Could not load this
  library: ... (running torch 2.16.0+xpu)
```

**Recovery.** Rebuild with `xpu_dequant/build_xpu_dequant.bat` (GGUF) or
`sol_attn_dg2/build_v2.bat` (OmniXPU). Set `TORCH_PATH` if the script cannot
find torch. Builds are reproducible - unchanged sources produce byte-identical
`.pyd` files - so a committed binary only changes when the code does.

---

## Choosing the AOT build by GPU name picks the wrong one

**Symptom.** A Battlemage card (B580, B570, B770) never gets the AOT kernel; the
first dequantize always costs 2.7 s.

**Diagnosis.** Matching on the marketing name cannot cover a family. `ocloc`
compiles per GPU **IP version**, and torch exposes the same string:

```python
torch.xpu.get_device_properties(torch.xpu.current_device()).version  # "12.55.8"
```

```bash
ocloc ids dg2   # 12.55.8   Xe-HPG / Arc A-series
ocloc ids bmg   # 20.1.0    Xe2 / Battlemage, every part
```

One `bmg` binary therefore serves B580, B570 and B770 alike.

**Two traps.**

- Query `current_device()`, not device 0. Integrated graphics frequently sits at
  index 0, and the op dispatches on the tensor's device, so a build selected for
  device 0 can belong to a different GPU than the one running it.
- A build for the wrong architecture still loads and registers; its kernels just
  never match, and the first call silently JIT-compiles. There is no error to
  catch - only the 2.7 s.

---

## ComfyUI loads the wrong tree

**Symptom.** You edit `update\test\ComfyUI`, restart, and your changes have no
effect. The log shows plugin paths you did not expect.

**Cause 1: `python313._pth`.** A `._pth` file makes CPython ignore
`sys.path[0]` entirely, and `python_embeded\python313._pth` lists
`../ComfyUI` first. With python at the portable root, that resolves to the
production tree two levels away from any `update\test\ComfyUI` you are editing.

```powershell
# What the interpreter actually resolves, before running ComfyUI:
python_embeded\python.exe -c "import sys; print(sys.path[0])"
```

**Cause 2: junctions.** `custom_nodes` entries are often directory junctions
pointing into another install. Loading succeeds and every path in the log looks
right, because the junction and its target are the same directory.

```powershell
Get-ChildItem <custom_nodes> -Force |
  Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint } |
  Select-Object Name, Target
```

This one is easy to miss: the log prints the junction path, so a kernel can
appear to load from the tree you are editing while physically residing in the
other one. Moving `python_embeded` beside the checkout fixes cause 1 for good -
`../ComfyUI` then resolves to the intended tree - and replacing each junction
with a real directory fixes cause 2.

---

## Models resolve to the wrong directory

**Symptom.** A node cannot find a model that clearly exists somewhere on disk.

**Diagnosis.** `extra_model_paths.yaml` decides this, and it is gitignored, so it
does not travel with the checkout. A `base_path` pointing at an old install will
keep working right up until that install is removed.

```powershell
Select-String -Path <log> -Pattern 'Adding extra search path'
```

**When moving installs.** Sweep by extension, not by directory name. Listing
`vae`, `loras` and `vae_approx` by hand misses
`latent_upscale_models` entirely - a 659 MB file that no workflow will tell you
about until an upscaler node runs:

```powershell
Get-ChildItem <models> -Recurse -File -Include *.safetensors,*.gguf,*.ckpt,*.pt,*.pth,*.bin |
  Where-Object { $_.Length -gt 1MB }
```

---

## Building the kernels

Two independent builds, both needing the Intel oneAPI compiler and a torch XPU
install:

| Repo | Script | Output |
|---|---|---|
| ComfyUI-GGUF | `xpu_dequant/build_xpu_dequant.bat` | `dg2`, `bmg`, `spir64` |
| ComfyUI-OmniXPU | `sol_attn_dg2/build_v2.bat` | `sol_sparse_dg2_v2` |

**A running ComfyUI locks the `.pyd` files.** The link step fails with
`unable to remove file: permission denied` and exit code 1104. Stop the server
first.

**Reproducibility.** Pass `/Brepro` to the linker. Without it the PE header
carries the build timestamp, so every rebuild produces a different binary even
when nothing changed - and a shipped `.pyd` diff then shows nothing meaningful.
Do not put `__DATE__`/`__TIME__` in the build info for the same reason; gate it
behind an opt-in macro used only for published builds.

**Verify before shipping.** A build can load and still register nothing:

```python
import torch
torch.ops.load_library(r"...\gguf_dequant_xpu_dg2.pyd")
print(torch.ops.comfyui_gguf_xpu.build_info())
print(hasattr(torch.ops.comfyui_gguf_xpu, "dequantize"))
```

---

## PyTorch fallback crashes on interpreter exit

**Symptom.** A script that dequantizes through the PyTorch fallback exits with
`-1073740791` (`0xC0000409`) even though every computation succeeded and the
final print ran.

**Trigger.** Large tensors, several calls, then `torch.xpu.empty_cache()`.
Measured: 1 iteration + `empty_cache` exits 0; 7 iterations + `empty_cache`
crashes 5 out of 5. The SYCL path does not reproduce it, and neither does
`del` without `empty_cache`.

**Scope.** It happens during interpreter teardown, so a long-running ComfyUI
process never reaches it. It does affect batch scripts and CI, where a non-zero
exit reads as a test failure.

**What to do.** Do not chase it in the plugin - the crash is inside PyTorch's
XPU cache teardown after many small allocations. Avoid calling
`torch.xpu.empty_cache()` immediately after a burst of fallback dequantizes, and
do not treat a non-zero exit from such a script as a correctness failure until
the output has been checked.

---

## Diagnostic checklist

When a run is slower than expected, in order:

1. `Shared Usage` above ~500 MiB -> paging. See "Pass 2 is much slower".
2. Copy engine above ~90% while compute is ~100% -> same cause.
3. `ABOVE watermark` spam -> the VBAR watermark is below the working set.
4. First-call stall of ~2.7 s -> SPIR-V build loaded, not an AOT one.
5. Every step slow but memory healthy -> check which plugin tree actually loaded.
6. Model not found -> `Adding extra search path` lines in the log.
