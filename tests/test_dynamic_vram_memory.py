"""AIMDO foreign residency must be visible to Comfy's existing memory policy."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def adapter(monkeypatch):
    aimdo = ModuleType("comfy_aimdo")
    aimdo.model_vbar = None
    monkeypatch.setitem(sys.modules, "comfy_aimdo", aimdo)
    path = Path(__file__).resolve().parents[1] / "adapters/dynamic_vram.py"
    spec = importlib.util.spec_from_file_location("_dynamic_vram_memory_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup_memory(adapter, physical=700, active=100, reserved=1100):
    xpu = SimpleNamespace(type="xpu", index=0)
    calls = []

    def original(device=None, torch_free_too=False):
        calls.append((device, torch_free_too))
        return (15900, 1000) if torch_free_too else 15900

    mm = SimpleNamespace(get_free_memory=original, get_torch_device=lambda: xpu)
    torch = SimpleNamespace(xpu=SimpleNamespace(
        mem_get_info=lambda dev: (physical, 16000),
        memory_stats=lambda dev: {"active_bytes.all.current": active,
                                  "reserved_bytes.all.current": reserved}))
    adapter._patch_free_memory(mm, torch)
    return mm, torch, xpu, calls


def test_foreign_residency_limits_available_memory(adapter):
    mm, _, xpu, calls = setup_memory(adapter)
    assert mm.get_free_memory(xpu) == 1700
    assert mm.get_free_memory(None, torch_free_too=True) == (1700, 1000)
    assert calls == []


def test_other_devices_keep_original_contract(adapter):
    mm, _, _, calls = setup_memory(adapter)
    cpu = SimpleNamespace(type="cpu")
    assert mm.get_free_memory(cpu, True) == (15900, 1000)
    assert calls == [(cpu, True)]


def test_repeated_install_is_idempotent(adapter):
    mm, torch, _, _ = setup_memory(adapter)
    wrapped = mm.get_free_memory
    adapter._patch_free_memory(mm, torch)
    assert mm.get_free_memory is wrapped


def test_device_query_failure_is_not_reported_as_free_capacity(adapter):
    mm, torch, _, _ = setup_memory(adapter)
    def failed(device):
        raise RuntimeError("device lost")
    torch.xpu.mem_get_info = failed
    with pytest.raises(RuntimeError, match="device lost"):
        mm.get_free_memory()


def test_correct_budget_activates_existing_inactive_model_trim(adapter):
    mm, torch, xpu, _ = setup_memory(adapter, physical=700, active=100, reserved=100)
    requested = SimpleNamespace(is_dynamic=lambda: True, load_device=xpu)
    physical = [700]
    freed = []

    def unload(device, size):
        physical[0] += size
        freed.append(size)
        return size

    inactive = SimpleNamespace(is_dynamic=lambda: True, loaded_size=lambda: 3000,
                               partially_unload=unload, offload_device="cpu")
    torch.xpu.mem_get_info = lambda dev: (physical[0], 16000)
    mm.current_loaded_models = [SimpleNamespace(model=inactive, device=xpu,
                                                is_dead=lambda: False)]
    # Use a hashable device, just as torch.device is hashable in production.
    class Device:
        type = "xpu"
        index = 0
    device = Device()
    requested.load_device = device
    mm.current_loaded_models[0].device = device
    adapter._trim_dynamic_boundary(mm, [requested], 2000)
    assert freed == [1300]
    assert mm.get_free_memory(device) == 2000


@pytest.mark.parametrize("master, trim, accounting, loader_wrapped", [
    ("1", "0", True, False),
    ("1", "1", True, True),
    ("0", "1", False, False),
])
def test_registry_keeps_memory_accounting_independent_of_trim(
    monkeypatch, master, trim, accounting, loader_wrapped,
):
    root = Path(__file__).resolve().parents[1]

    def load_module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    package = "_omnixpu_dynamic_vram_registry_test"
    config = load_module(f"{package}.config", root / "config.py")
    registry = load_module(f"{package}.patches", root / "patches/__init__.py")
    component, = [c for c in registry.COMPONENTS if c.module == "adapters/dynamic_vram.py"]
    monkeypatch.setattr(registry, "COMPONENTS", (component,))
    monkeypatch.setenv("OMNIXPU_ENABLE", master)
    monkeypatch.setenv("OMNIXPU_DYNAMIC_VRAM_BOUNDARY_TRIM", trim)
    monkeypatch.setattr(sys, "platform", "win32")

    xpu = SimpleNamespace(type="xpu", index=0)
    original_memory = lambda *args, **kwargs: 15900
    original_loader = lambda *args, **kwargs: None
    mm = ModuleType("comfy.model_management")
    mm.get_free_memory = original_memory
    mm.get_torch_device = lambda: xpu
    mm.load_models_gpu = original_loader
    mm.current_loaded_models = []
    mm.extra_reserved_memory = lambda: 0
    mm.minimum_inference_memory = lambda: 0
    comfy = ModuleType("comfy")
    comfy.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    torch = ModuleType("torch")
    torch.xpu = SimpleNamespace(
        mem_get_info=lambda dev: (700, 16000),
        memory_stats=lambda dev: {"reserved_bytes.all.current": 1100,
                                  "active_bytes.all.current": 100},
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    aimdo = ModuleType("comfy_aimdo")
    aimdo.model_vbar = None
    monkeypatch.setitem(sys.modules, "comfy_aimdo", aimdo)

    # 走正式启动用的注册入口，检查回收开关没有跳过显存统计。
    registry.apply_all_patches(config.Config())
    assert [item["status"] for item in registry.get_status()] == [
        "applied" if accounting else "skipped"
    ]
    assert mm.get_free_memory(xpu) == (1700 if accounting else 15900)
    assert (mm.load_models_gpu is not original_loader) is loader_wrapped


def test_soft_empty_cache_flushes_xpu_host_cache(adapter):
    events = []
    device = [SimpleNamespace(type="xpu", index=0)]
    mm = SimpleNamespace(
        soft_empty_cache=lambda force=False: events.append(("soft", force)),
        get_torch_device=lambda: device[0],
    )
    torch_mod = SimpleNamespace(
        accelerator=SimpleNamespace(
            empty_host_cache=lambda: events.append(("host_empty",))
        )
    )
    assert adapter._patch_soft_empty_cache(mm, torch_mod) is True
    assert adapter._patch_soft_empty_cache(mm, torch_mod) is False

    mm.soft_empty_cache(True)
    assert events == [("soft", True), ("host_empty",)]

    events.clear()
    device[0] = SimpleNamespace(type="cpu")
    mm.soft_empty_cache()
    assert events == [("soft", False)]


def test_aimdo_vbar_lifecycle_clears_host_cache_and_resets_peak_on_switch(adapter):
    events = []

    class FakeVBAR:
        def __init__(self, name, device=0):
            self.name = name
            self.device = device

        def prioritize(self, clamp=None):
            events.append(("prioritize", self.name, clamp))

    fake_vbar_mod = SimpleNamespace(
        ModelVBAR=FakeVBAR,
        _release_native_cache=lambda dev: (events.append(("release_native", dev)) or False),
    )
    mm = SimpleNamespace(
        unload_all_models=lambda: events.append(("unload_all",)),
    )
    torch_mod = SimpleNamespace(
        xpu=SimpleNamespace(
            synchronize=lambda dev: events.append(("sync", dev)),
            empty_cache=lambda: events.append(("empty_cache",)),
            reset_peak_memory_stats=lambda dev=None: events.append(("reset_peak", dev)),
        ),
        accelerator=SimpleNamespace(
            empty_host_cache=lambda: events.append(("host_empty",))
        ),
    )

    patched = adapter._patch_aimdo_vbar_lifecycle(mm, fake_vbar_mod, torch_mod)
    assert patched == ["native_cache_host_trim", "vbar_prioritize_reset"]

    vbar_a = FakeVBAR("H3", 0)
    vbar_b = FakeVBAR("VAE", 0)

    vbar_a.prioritize()
    assert ("reset_peak", 0) in events
    assert ("host_empty",) in events
    events.clear()

    # Re-prioritizing the same VBAR preserves its own peak_reserved estimate.
    vbar_a.prioritize()
    assert ("reset_peak", 0) not in events
    assert ("host_empty",) in events
    events.clear()

    # Switching to a different VBAR resets cross-model peak stats first.
    vbar_b.prioritize()
    assert ("reset_peak", 0) in events
    events.clear()

    # Full unload clears tracking so the next prioritize resets again.
    mm.unload_all_models()
    assert ("reset_peak", None) in events
    events.clear()
    vbar_b.prioritize()
    assert ("reset_peak", 0) in events
    events.clear()

    # _release_native_cache also flushes host cache (rate-limited).
    assert fake_vbar_mod._release_native_cache(0) is False
    assert ("host_empty",) in events
    events.clear()
    assert fake_vbar_mod._release_native_cache(0) is False
    assert ("host_empty",) not in events


def test_vbar_fault_suppresses_native_cache_trim_above_watermark(adapter):
    events = []
    page = 32 * 1024 ** 2

    def fake_release(device):
        events.append(("release_native", device))
        return True

    class FakeVBAR:
        def __init__(self, watermark, nr_pages=625):
            self.device = 0
            self.base_addr = 0x1000_0000
            self._wm = watermark
            self._nr = nr_pages

        def get_watermark(self):
            return self._wm

        def get_nr_pages(self):
            return self._nr

        def prioritize(self):
            pass

        def fault(self, alloc, size):
            return fake_vbar_mod._release_native_cache(self.device)

    fake_vbar_mod = SimpleNamespace(
        ModelVBAR=FakeVBAR,
        _release_native_cache=fake_release,
    )
    mm = SimpleNamespace(unload_all_models=lambda: None)
    torch_mod = SimpleNamespace(
        xpu=SimpleNamespace(
            synchronize=lambda dev: None,
            empty_cache=lambda: None,
            reset_peak_memory_stats=lambda dev=None: None,
        ),
        accelerator=SimpleNamespace(empty_host_cache=lambda: None),
    )

    patched = adapter._patch_aimdo_vbar_lifecycle(mm, fake_vbar_mod, torch_mod)
    assert "vbar_fault_watermark_guard" in patched

    # Above active watermark: suppress empty_cache thrashing.
    vbar = FakeVBAR(watermark=200, nr_pages=625)
    assert vbar.fault(vbar.base_addr + 210 * page, page) is False
    assert events == []

    # Below active watermark: allow recovery.
    assert vbar.fault(vbar.base_addr + 10 * page, page) is True
    assert events == [("release_native", 0)]
    events.clear()

    # Watermark == 0 (completely evicted): allow recovery.
    vbar._wm = 0
    assert vbar.fault(vbar.base_addr + 10 * page, page) is True
    assert events == [("release_native", 0)]
    events.clear()

    # Direct call outside fault() (e.g. host_buffer._prepare_xpu_copy) still runs.
    assert fake_vbar_mod._release_native_cache(0) is True
    assert events == [("release_native", 0)]

