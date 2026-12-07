"""Reclaim DynamicVRAM residency at Windows XPU model boundaries."""

from __future__ import annotations

import functools
import logging
import os
import sys
import threading
import time
import weakref
from contextlib import nullcontext

try:
    from comfy_aimdo import model_vbar as _aimdo_model_vbar
except ImportError:
    _aimdo_model_vbar = None


log = logging.getLogger("ComfyUI-OmniXPU")

_PATCH_MARKER = "__omnixpu_dynamic_vram_boundary_original__"
_FREE_MEMORY_MARKER = "__omnixpu_xpu_free_memory_original__"
_HOST_CACHE_MARKER = "__omnixpu_xpu_host_cache_original__"
_UNLOAD_ALL_MARKER = "__omnixpu_xpu_unload_all_original__"
_VBAR_PRIORITIZE_MARKER = "__omnixpu_vbar_prioritize_original__"
_VBAR_FAULT_MARKER = "__omnixpu_vbar_fault_original__"
_RELEASE_NATIVE_CACHE_MARKER = "__omnixpu_release_native_cache_original__"
_HOST_CACHE_TRIM_INTERVAL_SECONDS = 2.0
_VBAR_PAGE_SIZE = 32 * 1024 ** 2


def _empty_host_cache(torch_module):
    """Release unoccupied XPUCachingHostAllocator blocks back to WDDM Shared GPU memory."""
    accelerator = getattr(torch_module, "accelerator", None)
    empty_host = getattr(accelerator, "empty_host_cache", None)
    if empty_host is None:
        empty_host = getattr(
            getattr(torch_module, "_C", None), "_accelerator_emptyHostCache", None
        )
    if callable(empty_host):
        empty_host()
        return True
    return False


def _patch_soft_empty_cache(model_management, torch_module):
    """Flush PyTorch XPU's host staging cache alongside device cache clears.

    Non-blocking H2D copies from pageable CPU tensors allocate sycl::malloc_host
    staging blocks in XPUCachingHostAllocator, which Windows accounts under WDDM
    Shared GPU memory (nonlocal_usage). torch.xpu.empty_cache() leaves those
    blocks cached forever, causing AIMDO's WDDM budget check to see a permanent
    non-local deficit and evict the active VBAR working set.
    """
    original = getattr(model_management, "soft_empty_cache", None)
    if original is None or hasattr(original, _HOST_CACHE_MARKER):
        return False

    @functools.wraps(original)
    def soft_empty_cache(*args, **kwargs):
        result = original(*args, **kwargs)
        device = model_management.get_torch_device()
        if getattr(device, "type", None) == "xpu":
            _empty_host_cache(torch_module)
        return result

    setattr(soft_empty_cache, _HOST_CACHE_MARKER, original)
    model_management.soft_empty_cache = soft_empty_cache
    return True


def _patch_aimdo_vbar_lifecycle(model_management, model_vbar, torch_module):
    """Keep WDDM Shared GPU memory and cross-model peak stats clean for AIMDO VBARs."""
    patched = []
    if model_vbar is None:
        return patched

    last_vbar_by_device = {}

    original_unload_all = getattr(model_management, "unload_all_models", None)
    if original_unload_all is not None and not hasattr(original_unload_all, _UNLOAD_ALL_MARKER):
        @functools.wraps(original_unload_all)
        def unload_all_models(*args, **kwargs):
            result = original_unload_all(*args, **kwargs)
            last_vbar_by_device.clear()
            reset_peak = getattr(getattr(torch_module, "xpu", None), "reset_peak_memory_stats", None)
            if callable(reset_peak):
                reset_peak()
            return result

        setattr(unload_all_models, _UNLOAD_ALL_MARKER, original_unload_all)
        model_management.unload_all_models = unload_all_models

    original_release = getattr(model_vbar, "_release_native_cache", None)
    fault_state = threading.local()
    if callable(original_release) and not hasattr(original_release, _RELEASE_NATIVE_CACHE_MARKER):
        last_host_trim = [0.0]

        @functools.wraps(original_release)
        def release_native_cache(device):
            if getattr(fault_state, "suppress_native_cache_trim", False):
                return False
            released = original_release(device)
            now = time.monotonic()
            if now - last_host_trim[0] >= _HOST_CACHE_TRIM_INTERVAL_SECONDS:
                last_host_trim[0] = now
                try:
                    _empty_host_cache(torch_module)
                finally:
                    last_host_trim[0] = time.monotonic()
            return released

        setattr(release_native_cache, _RELEASE_NATIVE_CACHE_MARKER, original_release)
        model_vbar._release_native_cache = release_native_cache
        patched.append("native_cache_host_trim")

    vbar_cls = getattr(model_vbar, "ModelVBAR", None)
    original_fault = getattr(vbar_cls, "fault", None)
    if (
        sys.platform == "win32"
        and callable(original_fault)
        and not hasattr(original_fault, _VBAR_FAULT_MARKER)
    ):
        @functools.wraps(original_fault)
        def fault(self, alloc, size):
            # Mirror Linux's watermark exclusion (model_vbar.py): when an
            # above-watermark streaming weight misses VBAR, do not flush
            # PyTorch's reusable activation cache every 2s only for the next
            # op to reallocate it and evict VBAR right back down.
            suppress = False
            get_wm = getattr(self, "get_watermark", None)
            get_nr = getattr(self, "get_nr_pages", None)
            base_addr = getattr(self, "base_addr", None)
            if callable(get_wm) and callable(get_nr) and base_addr is not None:
                wm = int(get_wm())
                nr_pages = int(get_nr())
                offset = alloc - base_addr
                suppress = (0 < wm < nr_pages) and (offset + size > wm * _VBAR_PAGE_SIZE)
            prev = getattr(fault_state, "suppress_native_cache_trim", False)
            fault_state.suppress_native_cache_trim = suppress
            try:
                return original_fault(self, alloc, size)
            finally:
                fault_state.suppress_native_cache_trim = prev

        setattr(fault, _VBAR_FAULT_MARKER, original_fault)
        vbar_cls.fault = fault
        patched.append("vbar_fault_watermark_guard")

    original_prioritize = getattr(vbar_cls, "prioritize", None)
    if callable(original_prioritize) and not hasattr(original_prioritize, _VBAR_PRIORITIZE_MARKER):
        @functools.wraps(original_prioritize)
        def prioritize(self, *args, **kwargs):
            device = getattr(self, "device", None)
            xpu = getattr(torch_module, "xpu", None)
            sync = getattr(xpu, "synchronize", None)
            if callable(sync) and device is not None:
                sync(device)
            _empty_host_cache(torch_module)
            last_ref = last_vbar_by_device.get(device)
            if last_ref is None or last_ref() is not self:
                empty_cache = getattr(xpu, "empty_cache", None)
                if callable(empty_cache):
                    empty_cache()
                reset_peak = getattr(xpu, "reset_peak_memory_stats", None)
                if callable(reset_peak) and device is not None:
                    reset_peak(device)
                try:
                    last_vbar_by_device[device] = weakref.ref(self)
                except TypeError:
                    last_vbar_by_device.pop(device, None)
            return original_prioritize(self, *args, **kwargs)

        setattr(prioritize, _VBAR_PRIORITIZE_MARKER, original_prioritize)
        vbar_cls.prioritize = prioritize
        patched.append("vbar_prioritize_reset")

    return patched


def _patch_free_memory(model_management, torch_module):
    """Include foreign VBAR/sidecar allocations in Comfy's XPU budget.

    The native Torch allocator does not own VBAR pages. Subtracting only
    Torch active bytes from device capacity can therefore report an almost
    empty card while AIMDO has mapped most of it. Match Comfy's CUDA budget:
    global physical free memory plus reusable Torch allocator cache.
    """
    original = model_management.get_free_memory
    if hasattr(original, _FREE_MEMORY_MARKER):
        return

    @functools.wraps(original)
    def free_memory(dev=None, torch_free_too=False):
        device = model_management.get_torch_device() if dev is None else dev
        if getattr(device, "type", None) != "xpu":
            return original(dev, torch_free_too)
        physical_free, capacity = torch_module.xpu.mem_get_info(device)
        stats = torch_module.xpu.memory_stats(device)
        cached = max(0, int(stats["reserved_bytes.all.current"])
                     - int(stats["active_bytes.all.current"]))
        available = min(int(capacity), max(0, int(physical_free)) + cached)
        return (available, cached) if torch_free_too else available

    setattr(free_memory, _FREE_MEMORY_MARKER, original)
    model_management.get_free_memory = free_memory


def _load_argument(args, kwargs, name, position, default):
    if name in kwargs:
        return kwargs[name]
    if len(args) > position:
        return args[position]
    return default


def _expanded_models(models):
    pending = list(models)
    expanded = []
    seen = set()
    while pending:
        model = pending.pop(0)
        identity = id(model)
        if identity in seen:
            continue
        seen.add(identity)
        expanded.append(model)
        pending.extend(model.model_patches_models())
    return expanded


def _minimum_memory_required_argument(args, kwargs):
    # ComfyUI moved force_patch_weights ahead of minimum_memory_required in
    # newer signatures (0.33: models, memory_required, force_patch_weights,
    # minimum_memory_required), while 0.31 had minimum_memory_required at
    # position 2. Accept either, ignoring a bool (force_patch_weights) value.
    for position in (3, 2):
        candidate = _load_argument(
            args, kwargs, "minimum_memory_required", position, None
        )
        if candidate is not None and not isinstance(candidate, bool):
            return candidate
    return None


def _minimum_memory_target(model_management, args, kwargs):
    memory_required = _load_argument(args, kwargs, "memory_required", 0, 0)
    minimum_required = _minimum_memory_required_argument(args, kwargs)
    reserved = model_management.extra_reserved_memory()
    inference = model_management.minimum_inference_memory()
    req = max(int(memory_required or 0), int(minimum_required or 0))
    return max(inference, req + reserved)


def _inference_memory_budget(model_management, args, kwargs):
    memory_required = _load_argument(args, kwargs, "memory_required", 0, 0)
    minimum_required = _minimum_memory_required_argument(args, kwargs)
    reserved = model_management.extra_reserved_memory()
    req = max(int(memory_required or 0), int(minimum_required or 0))
    return max(0, int(req + reserved))


def _aimdo_budget_scope(models, budget):
    if _aimdo_model_vbar is None:
        return nullcontext(), ()
    budget_scope = getattr(_aimdo_model_vbar, "inference_memory_budget", None)
    if budget_scope is None:
        return nullcontext(), ()

    devices = sorted(
        {
            model.load_device.index
            for model in models
            if model.is_dynamic()
            and getattr(model.load_device, "type", None) == "xpu"
            and model.load_device.index is not None
        }
    )
    if not devices or budget <= 0:
        return nullcontext(), ()
    return budget_scope(budget, devices), tuple(devices)


def _trim_pass(model_management, device, target, requested, include_requested):
    reclaimed = 0
    trimmed = 0
    for loaded in reversed(model_management.current_loaded_models):
        model = loaded.model
        if loaded.device != device or loaded.is_dead() or not model.is_dynamic():
            continue
        is_requested = id(model) in requested
        if is_requested != include_requested:
            continue

        shortfall = target - model_management.get_free_memory(device)
        if shortfall <= 0:
            break
        if model.loaded_size() <= 0:
            continue

        reclaim_amount = model.loaded_size() if not include_requested else shortfall
        freed = int(model.partially_unload(model.offload_device, reclaim_amount))
        if freed > 0:
            reclaimed += freed
            trimmed += 1
    return reclaimed, trimmed


def _trim_dynamic_boundary(model_management, models, target):
    if not models or not all(model.is_dynamic() for model in models):
        return

    requested = {id(model) for model in models}
    devices = {model.load_device for model in models}
    for device in devices:
        if getattr(device, "type", None) != "xpu":
            continue

        # Inactive dynamic models (not in requested) yield their VRAM to the
        # active model entering execution, preventing cross-turn fragmentation.
        inactive_bytes, inactive_models = _trim_pass(
            model_management, device, float("inf"), requested, False
        )
        free_before = int(model_management.get_free_memory(device))
        active_bytes = 0
        active_models = 0
        if free_before < target:
            active_bytes, active_models = _trim_pass(
                model_management, device, target, requested, True
            )
        free_after = int(model_management.get_free_memory(device))
        if inactive_models == 0 and active_models == 0:
            continue
        log.info(
            "[OmniXPU] DynamicVRAM boundary trim: device=%s target=%.1fMiB "
            "free=%.1f->%.1fMiB reclaimed=%.1fMiB models=%d inactive/%d active",
            device,
            target / (1024 ** 2),
            free_before / (1024 ** 2),
            free_after / (1024 ** 2),
            (inactive_bytes + active_bytes) / (1024 ** 2),
            inactive_models,
            active_models,
        )


def _patch_model_loader(model_management):
    original = model_management.load_models_gpu
    if hasattr(original, _PATCH_MARKER):
        return

    @functools.wraps(original)
    def boundary_trimmed(models, *args, **kwargs):
        expanded = _expanded_models(models)
        target = _minimum_memory_target(model_management, args, kwargs)
        inference_budget = _inference_memory_budget(model_management, args, kwargs)
        _trim_dynamic_boundary(model_management, expanded, target)
        budget_scope, budget_devices = _aimdo_budget_scope(
            expanded, inference_budget
        )
        if budget_devices:
            log.info(
                "[OmniXPU] AIMDO inference budget: devices=%s "
                "minimum=%.1fMiB",
                ",".join(map(str, budget_devices)),
                inference_budget / (1024 ** 2),
            )
        with budget_scope:
            return original(models, *args, **kwargs)

    setattr(boundary_trimmed, _PATCH_MARKER, original)
    model_management.load_models_gpu = boundary_trimmed


def apply():
    if sys.platform != "win32":
        return False, "Windows only"

    import comfy.model_management
    import torch

    required = (
        "current_loaded_models",
        "extra_reserved_memory",
        "get_free_memory",
        "get_torch_device",
        "load_models_gpu",
        "minimum_inference_memory",
    )
    missing = [name for name in required if not hasattr(comfy.model_management, name)]
    if missing:
        return False, "missing ComfyUI hooks: " + ", ".join(missing)

    # Two independent concerns live in this adapter:
    #   1. get_free_memory() accounting -- ComfyUI's XPU branch computes
    #      ``total - torch_reserved``, which misses every allocation made
    #      outside the Torch allocator (aimdo VBAR pages, ESIMD sidecar USM).
    #      On a 16 GB card that over-reports free VRAM by ~8 GB, so the
    #      scheduler happily plans work that cannot fit.
    #   2. boundary trim -- reclaims DynamicVRAM residency at model
    #      boundaries. It deadlocks on VAE load, so it can be disabled.
    # Keep (1) always on; let (2) be switchable.
    patched_memory = False
    if hasattr(torch.xpu, "mem_get_info"):
        _patch_free_memory(comfy.model_management, torch)
        patched_memory = True
    patched_host_cache = _patch_soft_empty_cache(comfy.model_management, torch)
    vbar_hooks = _patch_aimdo_vbar_lifecycle(
        comfy.model_management, _aimdo_model_vbar, torch
    )
    if os.environ.get("OMNIXPU_DYNAMIC_VRAM_BOUNDARY_TRIM", "1") != "0":
        _patch_model_loader(comfy.model_management)
        trim = "boundary reclaim enabled"
    else:
        trim = "boundary reclaim disabled"
    parts = [
        "Windows XPU physical-memory budget" if patched_memory else "no mem_get_info",
        trim,
    ]
    if patched_host_cache:
        parts.append("host cache clear")
    if vbar_hooks:
        parts.extend(vbar_hooks)
    return True, "; ".join(parts)


__all__ = ["apply"]
