"""Scope ComfyUI's async weight prefetch to MiniMax H3 diffusion sampling.

A770 measurements on the 0.4 MP / 124-frame H3 workflow: leaving ComfyUI's
prefetch streams at their default produced a 37.9 s median sampling step,
while enabling two non-blocking offload streams for the duration of DiT
sampling produced 25.8 s. The gain comes from overlapping weight transfer with
compute inside the sampling loop.

Enabling it for the whole process is not safe here: model loading, the ClipProj
encoder release and VAE decoding all run outside the sampling loop and rely on
the default stream policy. This adapter therefore flips the two existing
ComfyUI switches only after the diffusion model is loaded and restores them at
the sampling boundary, waiting for the extra streams on the owner thread rather
than inside any allocation hook.
"""

from __future__ import annotations

import ctypes
from collections import Counter
import functools
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import torch


from .cast_buffer_lifetime import _release_module as _release_cast_alias

try:
    from comfy_aimdo import control as _aimdo_control
    from comfy_aimdo import model_vbar as _aimdo_model_vbar
except ImportError:
    _aimdo_control = None
    _aimdo_model_vbar = None

log = logging.getLogger("ComfyUI-OmniXPU")

_PATCH_MARKER = "_omnixpu_sampling_prefetch_patched"
_STREAMS = 2
_MIB = 1024 ** 2
_SLOT_LIMIT = 640 * _MIB
_HOST_LIMIT = 512 * _MIB
_DEFAULT_ACTIVATION_HEADROOM_MIB = 512
_DEFAULT_CAST_RECLAIM_MIB = 128
_HOST_HEADROOM = 2 * 1024 * _MIB
_PRE_SAMPLE_SLOT_CUSHION = 1024 * _MIB
_PRE_SAMPLE_PHYS_CUSHION = 1280 * _MIB
_STEP_DEFICIT_RECOVER_THRESHOLD = 384 * _MIB
_STEP_NONLOCAL_RECOVER_THRESHOLD = 256 * _MIB
_logged = False


def _empty_host_cache():
    accelerator = getattr(torch, "accelerator", None)
    empty_host = getattr(accelerator, "empty_host_cache", None)
    if empty_host is None:
        empty_host = getattr(getattr(torch, "_C", None), "_accelerator_emptyHostCache", None)
    if callable(empty_host):
        empty_host()


class _MemoryRange(ctypes.Structure):
    _fields_ = [("address", ctypes.c_void_p), ("size", ctypes.c_size_t)]


def _prefetch_mapped_weights(tensors):
    ranges = []
    total = 0
    for tensor in tensors:
        tensor = getattr(tensor, "_qdata", tensor)
        storage = tensor.untyped_storage()
        info = getattr(storage, "_comfy_tensor_file_slice", None)
        if info is None or not getattr(storage, "_comfy_tensor_mmap_refs", None):
            continue
        if tensor.storage_offset() or tensor.numel() * tensor.element_size() != info.size:
            continue
        if 0 < info.size <= _HOST_LIMIT - total:
            ranges.append(_MemoryRange(tensor.data_ptr(), info.size))
            total += info.size
    if not ranges:
        return 0
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    prefetch = kernel.PrefetchVirtualMemory
    prefetch.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(_MemoryRange), ctypes.c_ulong)
    prefetch.restype = ctypes.c_int
    # 让系统提前读入映射页，权重对象由本次任务持有到调用返回。
    return total if prefetch(kernel.GetCurrentProcess(), len(ranges), (_MemoryRange * len(ranges))(*ranges), 0) else 0


class _BlockLookahead:
    def __init__(self, device, model_management, model_prefetch, ops, memory, model, blocks, activation_headroom):
        self.device = device
        self.mm = model_management
        self.mp = model_prefetch
        self.ops = ops
        self.memory = memory
        self.activation_headroom = activation_headroom
        self.streams = [self.mm.new_stream(device) for _ in range(2)]
        self.ready = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-weight-prefetch")
        self.host_pending = None
        self.submitted = self.consumed = self.pending_at_consume = self.host_bytes = 0
        self.skipped = Counter()
        self.peak_slot = 0
        self.min_free_vram = None
        self.log_vram = os.environ.get("COMFY_H3_PERF_LOG") == "1"
        self.model = model
        self.block_indices = {id(block): i for i, block in enumerate(blocks)}
        self.forward_index = 0
        self.vram_logged = set()
        self.free_skip_min_gap = None
        self.free_skip_max_gap = 0
        self.free_skip_headroom_only = 0
        self.forward_counts = None

    def reclaim_bloated_cast_buffers(self):
        """Safely release oversized AIMDO cast buffers at forward boundaries.

        When vbar_fault falls back to cast buffers on an early tight block,
        the per-stream VRAMBuffers can balloon to ~1 GiB across the lookahead
        and demand streams and remain allocated for all remaining steps,
        starving the VRAM gate on subsequent forwards.

        Caller MUST have already waited on retiring_block and cleaned up
        prefetch queues so no live compute references those buffers.
        """
        raw_thresh = os.environ.get("OMNIXPU_H3_CAST_RECLAIM_MIB", str(_DEFAULT_CAST_RECLAIM_MIB))
        try:
            thresh_mib = int(raw_thresh)
        except ValueError:
            thresh_mib = _DEFAULT_CAST_RECLAIM_MIB
        if thresh_mib <= 0:
            return 0

        dev_idx = self.device.index
        cast_map = self.mm.STREAM_AIMDO_CAST_BUFFERS
        total_bytes = sum(
            buf.size() for buf in cast_map.values() if buf.device == dev_idx
        )
        if total_bytes <= thresh_mib * _MIB:
            return 0

        # Ensure every GPU stream and lookahead slot is completely idle before unmapping VA.
        if self.ready is not None:
            done, stream, block, modules = self.ready
            self.ready = None
            stream.synchronize()
            self.mp.cleanup_prefetched_modules(block, modules)

        torch.xpu.current_stream(self.device).synchronize()
        for stream in set(self.streams) | set(self.mm.STREAMS.get(self.device, ())) | set(cast_map.keys()):
            if stream is not None:
                stream.synchronize()

        # Sweep all residual _prefetch / prepared_patches aliases on h3_model before unmap
        # (same invariant enforced by cast_buffer_lifetime.py).
        aliases = [0, 0, 0]
        if self.model is not None:
            for mod in self.model.modules():
                pf, prep, blk = _release_cast_alias(self.mp, mod)
                aliases[0] += pf
                aliases[1] += prep
                aliases[2] += blk

        reclaimed = 0
        dropped_streams = 0
        for stream, buf in list(cast_map.items()):
            if buf.device == dev_idx and buf.size() > 64 * _MIB:
                reclaimed += buf.size()
                cast_map.pop(stream, None)
                dropped_streams += 1

        if reclaimed:
            log.info(
                "[OmniXPU] H3 步间回收膨胀 cast_buffers: %.1f MiB (%d streams, aliases=%d/%d/%d)",
                reclaimed / _MIB,
                dropped_streams,
                aliases[0],
                aliases[1],
                aliases[2],
            )
        return reclaimed

    def begin_forward(self):
        self.log_forward_counts()
        self.reclaim_bloated_cast_buffers()
        _empty_host_cache()
        self.forward_index += 1
        self.vram_logged.clear()
        if self.log_vram:
            self.forward_counts = (self.submitted, self.consumed, self.pending_at_consume, self.skipped.copy())

    def log_forward_counts(self):
        if self.forward_counts is None:
            return
        submitted, consumed, pending, skipped = self.forward_counts
        self.forward_counts = None
        reasons = self.skipped - skipped
        log.info("[H3Detail] prefetch forward=%d submitted=%d consumed=%d pending_at_handoff=%d skipped=%d reasons=%s",
                 self.forward_index, self.submitted - submitted, self.consumed - consumed,
                 self.pending_at_consume - pending, sum(reasons.values()),
                 ",".join(f"{reason}:{n}" for reason, n in sorted(reasons.items())) or "none")

    def _log_vram_gate(self, block, current, retiring, free, total, slot, blocked):
        if blocked in self.vram_logged or not log.isEnabledFor(logging.INFO):
            return
        self.vram_logged.add(blocked)

        def pinned_span(modules):
            # 只统计持有 VBar pin 的模块所请求的地址范围，页对齐由 AIMDO 管理。
            return sum(m._v[2] for m in modules
                       if getattr(m, "_prefetch", {}).get("signature") is not None)

        current_block, current_modules = current[1]
        retired_block, retired_modules = retiring[1:] if retiring is not None else (None, ())
        try:
            stats = torch.xpu.memory_stats(self.device)
            vbar = getattr(self.model, "dynamic_vbars", {}).get(self.device)
            cast_bytes = sum(buffer.size() for buffer in self.mm.STREAM_AIMDO_CAST_BUFFERS.values()
                             if buffer.device == self.device.index)
            memory = {
                "device_free": free,
                "device_total": total,
                "torch_allocated": stats["allocated_bytes.all.current"],
                "torch_reserved": stats["reserved_bytes.all.current"],
                "h3_vbar_loaded": vbar.loaded_size() if vbar is not None else 0,
                "h3_direct_weights": self.model.model_loaded_weight_memory,
                "aimdo_cast_buffers": cast_bytes,
                "current_pinned_span": pinned_span(current_modules),
                "retiring_pinned_span": pinned_span(retired_modules),
                "next_slot_estimate": slot,
                "activation_headroom": self.activation_headroom,
            }
        except (AttributeError, KeyError, RuntimeError) as exc:
            log.debug("[OmniXPU] H3 显存快照读取失败: %s", exc)
            return
        # H3 直驻权重可能已计入 PyTorch；模块地址范围也包含在 VBar 中，不能累加。
        log.info("[OmniXPU] H3 VRAM forward=%d gate=%s current_block=%s next_block=%s "
                 "retiring_block=%s %s", self.forward_index, "free_vram" if blocked else "pass",
                 self.block_indices.get(id(current_block), "na"), self.block_indices.get(id(block), "na"),
                 self.block_indices.get(id(retired_block), "none"),
                 " ".join(f"{name}_mib={value / _MIB:.1f}" for name, value in memory.items()))

    def hint_host(self, block):
        self._collect_host()
        if (block is None or self.host_pending is not None
                or self.mm.get_free_memory(torch.device("cpu")) < _HOST_HEADROOM + _HOST_LIMIT):
            return
        tensors = []
        for module in block.modules():
            if hasattr(module, "_v"):
                tensors.extend(t for t in (module.weight, module.bias) if t is not None)
        if tensors:
            self.host_pending = self.worker.submit(_prefetch_mapped_weights, tensors)

    def _collect_host(self, wait=False):
        future = self.host_pending
        if future is None or not (wait or future.done()):
            return
        self.host_pending = None
        try:
            self.host_bytes += future.result()
        except (AttributeError, OSError) as exc:
            log.debug("[OmniXPU] H3 RAM 预读失败: %s", exc)

    def candidate(self, block, current, retiring):
        modules = [m for m in block.modules() if hasattr(m, "_v")]
        if not modules:
            self.skipped["no_vbar"] += 1
            return None
        for module in modules:
            if not module._pin_state["fast_disk"]:
                self.skipped["storage"] += 1
                return None
            if module._pin_state["writable"]:
                self.skipped["writable"] += 1
                return None
            if module._combined_linear is not None:
                self.skipped["combined"] += 1
                return None
        weight_slots = 0
        for m in modules:
            tensors = [m.weight, m.bias]
            geometry = self.memory.tensors_to_geometries(tensors)
            weight_slots += self.memory.vram_aligned_size(tensors)
            if any(w is not None and w.dtype != g.dtype for w, g in zip(tensors, geometry)):
                weight_slots += self.memory.vram_aligned_size(geometry)
            for key in ("weight", "bias"):
                patch = getattr(m, key + "_lowvram_function", None)
                if patch is not None:
                    weight_slots += patch.memory_required()
        self.peak_slot = max(self.peak_slot, weight_slots)
        if weight_slots > _SLOT_LIMIT:
            self.skipped["slot_limit"] += 1
            return None
        physical_free, total = torch.xpu.mem_get_info(self.device)
        if self.min_free_vram is None or physical_free < self.min_free_vram:
            self.min_free_vram = physical_free
        gap = weight_slots + self.activation_headroom - physical_free
        if self.log_vram:
            if gap > 0:
                if self.free_skip_min_gap is None or gap < self.free_skip_min_gap:
                    self.free_skip_min_gap = gap
                self.free_skip_max_gap = max(self.free_skip_max_gap, gap)
                self.free_skip_headroom_only += int(physical_free >= weight_slots)
            self._log_vram_gate(block, current, retiring, physical_free, total, weight_slots, gap > 0)
        if gap > 0:
            self.skipped["free_vram"] += 1
            return None
        return modules

    def stage(self, block, modules, current_stream):
        # 当前块和下一块各用自己的 stream 与 cast buffer，旧槽在完成事件后才能复用。
        stream = self.streams[1] if current_stream == self.streams[0] else self.streams[0]
        try:
            self.ops.cast_modules_with_vbar(modules, None, self.device, None, True, transfer_stream=stream)
            done = stream.record_event()
        except BaseException as exc:
            stream.synchronize()
            self.mp.cleanup_prefetched_modules(block, modules)
            if isinstance(exc, torch.OutOfMemoryError):
                self.mm.STREAM_AIMDO_CAST_BUFFERS.pop(stream, None)
                self.skipped["oom"] += 1
                return
            raise
        self.ready = (done, stream, block, modules)
        self.submitted += 1

    def consume(self, queue, device, block):
        if self.ready is None:
            return False
        done, stream, staged, modules = self.ready
        if staged is not block or queue[1] is not block:
            raise RuntimeError("H3 预取队列顺序异常")
        if not done.query():
            self.pending_at_consume += 1
        torch.xpu.current_stream(device).wait_event(done)
        queue.pop(0)
        queue[0] = stream, (block, modules)
        self.ready = None
        self.consumed += 1
        return True

    def close(self):
        self.worker.shutdown(wait=True)
        self._collect_host(wait=True)
        for stream in self.streams:
            stream.synchronize()
        if self.ready is not None:
            _, _, block, modules = self.ready
            self.ready = None
            self.mp.cleanup_prefetched_modules(block, modules)

    def release_buffers(self):
        self.log_forward_counts()
        for stream in self.streams:
            self.mm.STREAM_AIMDO_CAST_BUFFERS.pop(stream, None)
        reasons = ",".join(f"{reason}:{n}" for reason, n in sorted(self.skipped.items())) or "none"
        min_free = "na" if self.min_free_vram is None else f"{self.min_free_vram / _MIB:.1f}"
        log.info("[OmniXPU] H3 预取 GPU 提交=%d 消费=%d 交接时未就绪=%d 跳过=%d，RAM 预读提示=%.3f MiB "
                 "skip_reasons=%s peak_slot_mib=%.1f min_free_vram_mib=%s",
                 self.submitted, self.consumed, self.pending_at_consume, sum(self.skipped.values()),
                 self.host_bytes / _MIB, reasons, self.peak_slot / _MIB, min_free)
        if self.free_skip_min_gap is not None:
            log.info("[OmniXPU] H3 VRAM skipped=%d estimated_slot_fits_without_headroom=%d "
                     "gate_shortfall_mib=%.1f..%.1f", self.skipped["free_vram"],
                     self.free_skip_headroom_only, self.free_skip_min_gap / _MIB, self.free_skip_max_gap / _MIB)


def _is_minimax_h3(model_patcher):
    model = getattr(model_patcher, "model", None)
    return type(model).__name__ == "MiniMaxH3"


def _estimate_h3_peak_reserved(h3_model, transformer_options):
    layout = transformer_options.get("minimax_h3_layout") if isinstance(transformer_options, dict) else None
    seq_len = int(getattr(layout, "seq_len", 0) or 0)
    if seq_len <= 0:
        return 0
    dm = getattr(h3_model, "diffusion_model", None)
    hidden = int(getattr(dm, "hidden_size", 5376) or 5376)
    x_bytes = seq_len * hidden * 2
    # Measured A770 peaks with chunked MLP + sliced QKV:
    # 83,114 tokens (852 MiB x) -> ~4.1 GiB resv; 119,966 tokens (1,230 MiB x) -> 5.74 GiB resv.
    return int(x_bytes * 4.8) + 256 * _MIB


class _DXGIGUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _DXGIVideoMemoryInfo(ctypes.Structure):
    _fields_ = [
        ("Budget", ctypes.c_uint64),
        ("CurrentUsage", ctypes.c_uint64),
        ("AvailableForReservation", ctypes.c_uint64),
        ("CurrentReservation", ctypes.c_uint64),
    ]


def _query_dxgi_vram_usage():
    """Return (local_usage, local_budget, nonlocal_usage) in bytes for the primary discrete GPU."""
    if sys.platform != "win32":
        return None
    try:
        dxgi = ctypes.WinDLL("dxgi")
        iid_factory4 = _DXGIGUID(
            0x1BC6EA02, 0xEF36, 0x464F, (ctypes.c_ubyte * 8)(0xBF, 0x0C, 0x21, 0xCA, 0x39, 0xE5, 0x16, 0x8A)
        )
        iid_adapter3 = _DXGIGUID(
            0x645967A4, 0x1392, 0x4310, (ctypes.c_ubyte * 8)(0xA7, 0x98, 0x80, 0x53, 0xCE, 0x3E, 0x93, 0xFD)
        )
        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory4), ctypes.byref(factory)) != 0 or not factory:
            return None
        vtable_f = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        release_fn = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
        enum_adapters = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
        )(vtable_f[12])
        best = None
        try:
            idx = 0
            while True:
                adapter = ctypes.c_void_p()
                if enum_adapters(factory, idx, ctypes.byref(adapter)) != 0 or not adapter:
                    break
                idx += 1
                try:
                    vt_a = ctypes.cast(ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                    qi = ctypes.WINFUNCTYPE(
                        ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGIGUID), ctypes.POINTER(ctypes.c_void_p)
                    )(vt_a[0])
                    a3 = ctypes.c_void_p()
                    if qi(adapter, ctypes.byref(iid_adapter3), ctypes.byref(a3)) == 0 and a3:
                        try:
                            vt_a3 = ctypes.cast(ctypes.cast(a3, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                            query_vmi = ctypes.WINFUNCTYPE(
                                ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(_DXGIVideoMemoryInfo)
                            )(vt_a3[14])
                            loc, nloc = _DXGIVideoMemoryInfo(), _DXGIVideoMemoryInfo()
                            if query_vmi(a3, 0, 0, ctypes.byref(loc)) == 0 and query_vmi(a3, 0, 1, ctypes.byref(nloc)) == 0:
                                # Pick the adapter with non-zero NonLocal budget and largest Local usage (or budget).
                                if nloc.Budget > 0 and loc.Budget > 512 * _MIB:
                                    cand = (int(loc.CurrentUsage), int(loc.Budget), int(nloc.CurrentUsage))
                                    if best is None or cand[0] > best[0] or (cand[0] == best[0] and cand[1] > best[1]):
                                        best = cand
                        finally:
                            release_fn(vt_a3[2])(a3)
                finally:
                    release_fn(vt_a[2])(adapter)
        finally:
            release_fn(vtable_f[2])(factory)
        return best
    except OSError:
        return None


def _free_inactive_vbars(device, model_management, h3_model, h3_vbar):
    """Free all non-H3 dynamic VBARs on `device`, scanning both ComfyUI and AIMDO live sets."""
    reclaimed = 0
    count = 0
    seen = set()
    if h3_vbar is not None:
        seen.add(id(h3_vbar))
    dev_idx = device.index

    def _reclaim_one(vbar):
        nonlocal reclaimed, count
        if vbar is None or id(vbar) in seen:
            return
        seen.add(id(vbar))
        loaded = int(vbar.loaded_size())
        if loaded > 0:
            freed = int(vbar.free_memory(loaded))
            if freed > 0:
                reclaimed += freed
                count += 1

    for loaded in list(model_management.current_loaded_models):
        if loaded.device != device or loaded.is_dead():
            continue
        patcher = loaded.model
        if not patcher.is_dynamic():
            continue
        other_model = getattr(patcher, "model", None)
        if other_model is h3_model:
            continue
        _reclaim_one(getattr(other_model, "dynamic_vbars", {}).get(device))

    live_vbars = getattr(_aimdo_model_vbar, "_live_vbars", None)
    if live_vbars is not None:
        for vbar in list(live_vbars):
            if getattr(vbar, "device", None) == dev_idx:
                _reclaim_one(vbar)

    return reclaimed, count


def _prepare_h3_sampling_vram(device, model_management, h3_model, transformer_options, first_forward):
    """Keep H3 sampling under the Windows WDDM local VRAM budget.

    On Windows XPU with OMNIXPU_DYNAMIC_VRAM_BOUNDARY_TRIM=0, entering pass 2
    leaves the prior pass's high-watermark H3 VBAR plus MiniMaxH3VideoVAE's
    VBAR (~2.68 GiB) resident. Allocating pass 2's ~5.9 GiB activation pool on
    top pushes 1-2 GiB into WDDM Shared System Memory (PCIe paging thrash).
    Evicting inactive VBARs and trimming only the tail excess of H3's VBAR at
    this queue-safe boundary keeps activations 100% in local GDDR6 while
    preserving the maximum safe resident VBAR working set.
    """
    if (
        sys.platform != "win32"
        or getattr(device, "type", None) != "xpu"
        or os.environ.get("OMNIXPU_H3_PRE_SAMPLE_TRIM", "1") == "0"
    ):
        return

    h3_vbar = getattr(h3_model, "dynamic_vbars", {}).get(device)
    dev_idx = device.index

    if first_forward:
        torch.xpu.synchronize(device)
        torch.xpu.empty_cache()
        _empty_host_cache()

        reclaimed_inactive, reclaimed_models = _free_inactive_vbars(
            device, model_management, h3_model, h3_vbar
        )

        reclaimed_h3 = 0
        estimated_peak = _estimate_h3_peak_reserved(h3_model, transformer_options)
        stats = torch.xpu.memory_stats(device)
        current_resv = int(stats.get("reserved_bytes.all.current", 0))
        current_alloc = int(stats.get("allocated_bytes.all.current", 0))
        if h3_vbar is not None and estimated_peak > 0 and int(h3_vbar.loaded_size()) > 0:
            if _aimdo_control is not None and hasattr(_aimdo_control, "publish_torch_cached_bytes"):
                _aimdo_control.publish_torch_cached_bytes(dev_idx, max(0, current_resv - current_alloc))
            growth_needed = max(0, estimated_peak - current_resv)
            probe_bytes = growth_needed + _PRE_SAMPLE_SLOT_CUSHION
            aimdo_deficit = 0
            if _aimdo_control is not None and hasattr(_aimdo_control, "get_xpu_memory_deficit"):
                d = _aimdo_control.get_xpu_memory_deficit(dev_idx, probe_bytes)
                if d is not None and d > 0:
                    aimdo_deficit = int(d)
            dxgi_deficit = 0
            dxgi = _query_dxgi_vram_usage()
            if dxgi is not None:
                loc_used, loc_budget, nloc_used = dxgi
                dxgi_deficit = max(0, loc_used + nloc_used + probe_bytes + _PRE_SAMPLE_PHYS_CUSHION - loc_budget)
            phys_free, _ = torch.xpu.mem_get_info(device)
            phys_deficit = max(0, probe_bytes + _PRE_SAMPLE_PHYS_CUSHION - int(phys_free))
            shortfall = max(aimdo_deficit, dxgi_deficit, phys_deficit)
            if shortfall > 0:
                reclaimed_h3 = int(h3_vbar.free_memory(shortfall))

        if reclaimed_inactive > 0 or reclaimed_h3 > 0:
            phys_free_after, _ = torch.xpu.mem_get_info(device)
            h3_loaded_after = int(h3_vbar.loaded_size()) if h3_vbar is not None else 0
            log.info(
                "[OmniXPU] H3 采样前显存整理: 释放非活跃VBAR=%.1f MiB (%d vbars) 裁剪H3尾部VBAR=%.1f MiB "
                "H3常驻=%.1f MiB torch_resv=%.1f MiB 剩余物理显存=%.1f MiB 预估激活峰值=%.1f MiB",
                reclaimed_inactive / _MIB,
                reclaimed_models,
                reclaimed_h3 / _MIB,
                h3_loaded_after / _MIB,
                current_resv / _MIB,
                phys_free_after / _MIB,
                estimated_peak / _MIB,
            )
        return

    # Subsequent forwards: intervene immediately if WDDM spilled to Shared Memory or overcommitted Local.
    deficit_now = 0
    if _aimdo_control is not None and hasattr(_aimdo_control, "get_xpu_memory_deficit"):
        d = _aimdo_control.get_xpu_memory_deficit(dev_idx, 0)
        if d is not None and d > 0:
            deficit_now = int(d)
    dxgi = _query_dxgi_vram_usage()
    nloc_now = dxgi[2] if dxgi is not None else 0
    if deficit_now < _STEP_DEFICIT_RECOVER_THRESHOLD and nloc_now < _STEP_NONLOCAL_RECOVER_THRESHOLD:
        return

    torch.xpu.synchronize(device)
    stats_before = torch.xpu.memory_stats(device)
    peak_resv = int(stats_before.get("reserved_bytes.all.peak", 0))
    resv_before = int(stats_before.get("reserved_bytes.all.current", 0))
    torch.xpu.empty_cache()
    _empty_host_cache()
    reclaimed_inactive, _ = _free_inactive_vbars(device, model_management, h3_model, h3_vbar)
    stats_after = torch.xpu.memory_stats(device)
    resv_after = int(stats_after.get("reserved_bytes.all.current", 0))
    alloc_after = int(stats_after.get("allocated_bytes.all.current", 0))
    if _aimdo_control is not None and hasattr(_aimdo_control, "publish_torch_cached_bytes"):
        _aimdo_control.publish_torch_cached_bytes(dev_idx, max(0, resv_after - alloc_after))

    target_peak = max(peak_resv, _estimate_h3_peak_reserved(h3_model, transformer_options))
    probe_bytes = max(0, target_peak - resv_after) + _PRE_SAMPLE_SLOT_CUSHION
    aimdo_after = 0
    if _aimdo_control is not None and hasattr(_aimdo_control, "get_xpu_memory_deficit"):
        d_after = _aimdo_control.get_xpu_memory_deficit(dev_idx, probe_bytes)
        if d_after is not None and d_after > 0:
            aimdo_after = int(d_after)
    phys_free, _ = torch.xpu.mem_get_info(device)
    phys_after = max(0, probe_bytes + _PRE_SAMPLE_PHYS_CUSHION - int(phys_free))
    shortfall = max(aimdo_after, phys_after, nloc_now)
    reclaimed_h3 = 0
    if shortfall > 0 and h3_vbar is not None and int(h3_vbar.loaded_size()) > 0:
        reclaimed_h3 = int(h3_vbar.free_memory(shortfall))
    log.info(
        "[OmniXPU] H3 步间WDDM压力恢复: deficit=%.1f MiB shared=%.1f MiB torch_resv=%.1f->%.1f MiB "
        "非活跃VBAR=%.1f MiB 裁剪H3尾部VBAR=%.1f MiB",
        deficit_now / _MIB,
        nloc_now / _MIB,
        resv_before / _MIB,
        resv_after / _MIB,
        reclaimed_inactive / _MIB,
        reclaimed_h3 / _MIB,
    )


def _install_scope(comfy_samplers, model_management, model_prefetch):
    original_sample = comfy_samplers.CFGGuider.sample
    original_make_queue = model_prefetch.make_prefetch_queue
    original_queue_pop = getattr(model_prefetch, "prefetch_queue_pop", None)
    state = {"active": False, "enabled": False}
    block_counter = [0]
    lookahead_enabled = sys.platform == "win32" and os.environ.get("OMNIXPU_H3_LOOKAHEAD", "0") == "1"
    event_release = lookahead_enabled or os.environ.get("OMNIXPU_H3_EVENT_RELEASE", "0") == "1"
    retiring_block = None
    stage_after_compute = False
    lookahead = None
    lookahead_queue = None
    h3_blocks = ()
    h3_model = None
    if lookahead_enabled:
        import comfy.memory_management as memory
        import comfy.ops as ops

        raw_headroom = os.environ.get("OMNIXPU_H3_ACTIVATION_HEADROOM_MIB", str(_DEFAULT_ACTIVATION_HEADROOM_MIB))
        try:
            headroom_mib = int(raw_headroom)
        except ValueError:
            headroom_mib = 0
        if not 128 <= headroom_mib <= _DEFAULT_ACTIVATION_HEADROOM_MIB:
            headroom_mib = _DEFAULT_ACTIVATION_HEADROOM_MIB
            log.warning("[OmniXPU] H3 预取激活余量必须为 128–512 MiB 的整数，使用默认值 %d MiB", headroom_mib)
        activation_headroom = headroom_mib * _MIB

    def release_retired(wait=False):
        nonlocal retiring_block
        if retiring_block is None:
            return
        done, block, modules = retiring_block
        if not done.query():
            if not wait:
                return
            done.synchronize()
        retiring_block = None
        model_prefetch.cleanup_prefetched_modules(block, modules)

    def make_prefetch_queue(queue, device, transformer_options):
        global _logged
        nonlocal lookahead, lookahead_queue
        is_h3_blocks = bool(h3_blocks and tuple(queue) == h3_blocks)
        if state["enabled"]:
            release_retired(wait=True)
            model_prefetch.cleanup_prefetch_queues()
            if is_h3_blocks:
                if lookahead is not None:
                    lookahead.reclaim_bloated_cast_buffers()
                _prepare_h3_sampling_vram(
                    device, model_management, h3_model, transformer_options, first_forward=False
                )
        if state["active"] and not state["enabled"] and device.type == "xpu":
            # Entering the first sampling step: the diffusion model is fully
            # loaded, so the extra streams can no longer disturb model loading.
            torch.xpu.current_stream(device).synchronize()
            if is_h3_blocks:
                _prepare_h3_sampling_vram(
                    device, model_management, h3_model, transformer_options, first_forward=True
                )
            model_management.NUM_STREAMS = _STREAMS
            model_management.args.force_non_blocking = True
            state["enabled"] = True
            block_counter[0] = 0
            if not _logged:
                log.info(
                    "[OmniXPU] H3 sampling prefetch: %d non-blocking offload "
                    "streams", _STREAMS,
                )
                _logged = True
        native_queue = original_make_queue(queue, device, transformer_options)
        if (lookahead_enabled and state["enabled"] and device.type == "xpu"
                and native_queue is not None and is_h3_blocks):
            if lookahead is None:
                lookahead = _BlockLookahead(
                    device, model_management, model_prefetch, ops, memory, h3_model, h3_blocks, activation_headroom,
                )
                log.info("[OmniXPU] H3 双缓冲预取激活余量: %d MiB，下一块提交在当前块计算入队%s",
                         headroom_mib, "后" if stage_after_compute else "前")
            lookahead.begin_forward()
            lookahead_queue = native_queue
            # 第一轮先预读第 2 块，后续每次只向前提示一个块。
            if len(queue) > 1:
                lookahead.hint_host(queue[1])
        return native_queue

    def stage_next(queue):
        target = queue[1]
        if target is not None:
            modules = lookahead.candidate(target, queue[0], retiring_block)
            if modules is not None:
                release_retired(wait=True)
                lookahead.stage(target, modules, queue[0][0])

    def prefetch_queue_after_block(queue):
        if stage_after_compute and lookahead is not None and queue is lookahead_queue:
            # 当前块的计算已经入队，等待旧槽和搬运下一块可以与这批计算重叠。
            stage_next(queue)

    def prefetch_queue_pop(queue, device, module, *args, **kwargs):
        nonlocal retiring_block
        use_lookahead = lookahead is not None and queue is lookahead_queue
        if state["enabled"] and getattr(device, "type", None) == "xpu":
            block_counter[0] += 1
            if not use_lookahead and block_counter[0] % 10 == 0:
                torch.xpu.current_stream(device).synchronize()
            if event_release and queue and queue[0] is not None:
                offload_stream, (block, modules) = queue[0]
                compute_stream = torch.xpu.current_stream(device)
                # 旧块最后一次使用之后记录事件，继续保留原本的拷贝流复用依赖。
                done = compute_stream.record_event()
                if offload_stream is not None:
                    # 拷贝流和回收逻辑使用同一个完成事件，避免再记录一次。
                    offload_stream.wait_event(done)
                # 只保留一个等待释放的旧块，避免迟迟未完成的块占满显存；
                # 块循环结束 (module is None) 时同步解 pin 最后一块，避免跨步残留 pin_count。
                release_retired(wait=True)
                retiring_block = (done, block, modules)
                queue[0] = None
                release_retired(wait=(module is None))
        if not use_lookahead or not lookahead.consume(queue, device, module):
            result = original_queue_pop(queue, device, module, *args, **kwargs)
        else:
            result = None
        if use_lookahead and module is not None:
            if len(queue) > 2:
                lookahead.hint_host(queue[2])
            if not stage_after_compute:
                stage_next(queue)
        return result

    @functools.wraps(original_sample)
    def sample(self, *args, **kwargs):
        nonlocal h3_blocks, h3_model, lookahead, lookahead_queue, stage_after_compute
        if not _is_minimax_h3(getattr(self, "model_patcher", None)):
            return original_sample(self, *args, **kwargs)
        previous_streams = model_management.NUM_STREAMS
        previous_non_blocking = model_management.args.force_non_blocking
        state["active"] = True
        state["enabled"] = False
        stage_after_compute = os.environ.get("OMNIXPU_H3_PREFETCH_AFTER_COMPUTE", "1") == "1"
        h3_model = self.model_patcher.model
        h3_blocks = tuple(getattr(getattr(h3_model, "diffusion_model", None), "blocks", ()))
        try:
            return original_sample(self, *args, **kwargs)
        finally:
            # Owner boundary: drain the extra streams before restoring the
            # default policy that model loading and VAE decoding depend on.
            try:
                if state["enabled"]:
                    device = self.model_patcher.load_device
                    torch.xpu.current_stream(device).synchronize()
                    for stream in model_management.STREAMS.get(device, ()):
                        stream.synchronize()
                    try:
                        if lookahead is not None:
                            lookahead.close()
                    finally:
                        try:
                            release_retired(wait=True)
                        finally:
                            model_prefetch.cleanup_prefetch_queues()
                    if lookahead is not None:
                        lookahead.release_buffers()
                    _empty_host_cache()
            finally:
                lookahead = lookahead_queue = None
                h3_blocks = ()
                h3_model = None
                model_management.NUM_STREAMS = previous_streams
                model_management.args.force_non_blocking = previous_non_blocking
                state["active"] = False
                state["enabled"] = False

    setattr(make_prefetch_queue, _PATCH_MARKER, True)
    setattr(sample, _PATCH_MARKER, True)
    model_prefetch.make_prefetch_queue = make_prefetch_queue
    if original_queue_pop is not None:
        setattr(prefetch_queue_pop, _PATCH_MARKER, True)
        model_prefetch.prefetch_queue_pop = prefetch_queue_pop
        model_prefetch.prefetch_queue_after_block = prefetch_queue_after_block
    comfy_samplers.CFGGuider.sample = sample


def apply():
    import comfy.model_management as model_management
    import comfy.model_prefetch as model_prefetch
    import comfy.samplers as comfy_samplers

    if getattr(comfy_samplers.CFGGuider.sample, _PATCH_MARKER, False):
        return True, None
    _install_scope(comfy_samplers, model_management, model_prefetch)
    return True, None
