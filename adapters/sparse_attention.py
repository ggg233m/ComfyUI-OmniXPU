"""Let upstream block-sparse eligibility recognize Kitchen's native XPU API."""
from __future__ import annotations

import ast
import inspect
import logging
import os
import sys
import textwrap
from contextlib import nullcontext
from functools import update_wrapper
from pathlib import Path

_MARKER = "__omnixpu_sparse_eligibility_original__"

# Sink-range adaptation is separate from the eligibility patch: it replaces a
# whole method, so it gets its own marker and can be enabled independently.
_SINKS_MARKER = "__omnixpu_precise_sink_original__"
_SELECTION_MARKER = "__omnixpu_selection_original__"
_EXECUTOR_MARKER = "__omnixpu_executor_original__"
_ELIGIBILITY_MARKER = "__omnixpu_eligibility_original__"
_SINK_MODE = "exact_kv_precise"
_SINK_MODE_TOOLTIP_SUFFIX = (
    " exact_kv_precise: same as exact_kv_and_rows but the exact-KV window stops at the "
    "first reference segment, so reference rows participate in sparse selection instead "
    "of being forced exact. Use it when a reference video occupies the ref slots; tau "
    "then actually changes the keep rate, at the cost of attending reference rows "
    "approximately."
)


def _extend_device_guard(function, tensor_name):
    """Change one explicit CUDA exclusion while retaining the upstream body."""
    if function.__closure__:
        raise ValueError("upstream eligibility unexpectedly captures closure state")
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("upstream eligibility source is not a function")
    definition = tree.body[0]
    if definition.name != function.__name__ or definition.decorator_list:
        raise ValueError("upstream eligibility definition is unsupported")
    guards = []
    expected = ast.dump(ast.parse(f"{tensor_name}.device.type", mode="eval").body)
    for node in ast.walk(definition):
        if (isinstance(node, ast.Compare) and len(node.ops) == 1
                and isinstance(node.ops[0], ast.NotEq)
                and ast.dump(node.left) == expected
                and len(node.comparators) == 1
                and isinstance(node.comparators[0], ast.Constant)
                and node.comparators[0].value == "cuda"):
            guards.append(node)
    if len(guards) != 1:
        raise ValueError("expected exactly one explicit CUDA device exclusion")
    guards[0].ops = [ast.NotIn()]
    guards[0].comparators = [ast.Tuple(
        elts=[ast.Constant("cuda"), ast.Constant("xpu")], ctx=ast.Load())]
    for node in ast.walk(definition):
        if isinstance(node, ast.Constant) and node.value == "not on CUDA":
            node.value = "not on CUDA or XPU"
    namespace = {}
    exec(compile(ast.fix_missing_locations(tree), inspect.getfile(function), "exec"),
         function.__globals__, namespace)
    adapted = update_wrapper(namespace[function.__name__], function)
    setattr(adapted, _MARKER, function)
    return adapted


def _adapt_sinks(patch_cls):
    """Add the exact_kv_precise sink mode without editing ComfyUI's file.

    Upstream pins every packed row before the target `video` segment as an exact
    KV sink, which assumes the prefix is ~3% of the sequence (text plus one image
    plus audio). MiniMax-H3 packs reference *videos* into the same ref_img region,
    so a 227-frame reference alone occupies 534 blocks - 29% of a 118,576-token
    pass, 42% of an 81,724-token one - and tau stops having any effect.

    The precise mode truncates the sink at the first reference segment. The
    audio query window still ends at the target video start: it is a different
    bound, and reusing the truncated one would collapse it to an empty interval
    because the target audio segment starts after the video segment begins.
    """
    original = patch_cls.sinks
    if hasattr(original, _SINKS_MARKER):
        return True, "already adapted"

    def sinks(self, transformer_options, tokens):
        layout = transformer_options.get("minimax_h3_layout")
        if self.sink_conditioning == "off" or layout is None:
            return (0, 0), (0, 0)
        if layout.seq_len != tokens:
            # Dropping every sink silently would be a quality cliff with no trace.
            self.log_once(("sink-seq-mismatch", layout.seq_len, tokens),
                          f"layout seq_len {layout.seq_len} != {tokens} tokens; "
                          f"sink conditioning disabled for this call")
            return (0, 0), (0, 0)
        video = next(((a, b) for a, b, kind in layout.segments if kind == "video"), None)
        if video is None or video[0] <= 0:
            return (0, 0), (0, 0)
        sink_end = video[0]
        if self.sink_conditioning == _SINK_MODE:
            for start, _end, kind in layout.segments:
                if kind in ("ref_img", "ref_audio"):
                    sink_end = start
                    break
        # Upstream keeps the tile size as a module constant, not an attribute.
        block = getattr(sys.modules.get(patch_cls.__module__), "BLOCK_SIZE", 64) or 64
        sink_blocks = (0, (sink_end + block - 1) // block)
        if self.sink_conditioning not in ("exact_kv_and_rows", _SINK_MODE):
            return sink_blocks, (0, 0)
        video_blocks = (0, (video[0] + block - 1) // block)
        audio = next(((a, b) for a, b, kind in layout.segments if kind == "audio"), None)
        if audio is None:
            return sink_blocks, (0, video_blocks[1])
        return sink_blocks, (audio[0] // block, video_blocks[1])

    setattr(sinks, _SINKS_MARKER, original)
    patch_cls.sinks = sinks
    return True, ""


def _adapt_node_schema(node_cls):
    """Adapt the node schema for XPU in one place.

    Two independent changes are needed and both live on define_schema, so they
    are applied by a single wrapper. Wrapping twice would leave whichever ran
    last in charge, and the earlier one would silently disappear.

    1. sink_conditioning gains exact_kv_precise. Upstream pins every packed row
       before the target `video` segment as an exact KV sink, assuming a ~3%
       prefix. MiniMax-H3 packs reference *videos* into the ref_img region, so a
       227-frame reference occupies 534 blocks - 29% of a 118,576-token pass -
       and tau stops having any effect. The precise mode truncates the sink at
       the first reference segment.
    2. The `vsa` method is hidden. VSA needs 3D video-cube tiling and a learned
       coarse branch; this file's producer is plain block-sparse and upstream
       reaches it through a CUDA-only build, so a VSA checkpoint would fail on
       the first block rather than degrade gracefully.
    """
    define_schema = node_cls.define_schema
    _target = getattr(define_schema, "__func__", define_schema)
    if hasattr(_target, _SINKS_MARKER):
        return True, "already adapted"

    def patched_define_schema(cls):
        schema = define_schema.__func__(cls) if hasattr(define_schema, "__func__") else define_schema(cls)
        notes = []
        for item in getattr(schema, "inputs", ()):
            item_id = getattr(item, "id", None)
            if item_id == "sink_conditioning":
                options = list(getattr(item, "options", ()) or ())
                if _SINK_MODE not in options:
                    if options and options[-1] == "off":
                        options.insert(len(options) - 1, _SINK_MODE)
                    else:
                        options.append(_SINK_MODE)
                    item.options = options
                    tooltip = getattr(item, "tooltip", "") or ""
                    if _SINK_MODE not in tooltip:
                        item.tooltip = tooltip + _SINK_MODE_TOOLTIP_SUFFIX
                    notes.append("sink mode added")
            elif item_id == "selection":
                options = list(getattr(item, "options", ()) or ())
                kept = [o for o in options if getattr(o, "key", None) != "vsa"]
                if len(kept) != len(options):
                    item.options = kept
                    tooltip = getattr(item, "tooltip", "") or ""
                    vsa_sentence = ("vsa: Video Sparse Attention (FastVideo) uses 3D video-cube tiling "
                                    "and a learned coarse attention branch; requires FastH3 model weights.")
                    if vsa_sentence in tooltip:
                        item.tooltip = tooltip.replace(vsa_sentence, "").replace("  ", " ").strip()
                    notes.append("vsa hidden")
        return schema

    patched_define_schema = classmethod(patched_define_schema)
    # Mark the underlying function too: define_schema is read back as a
    # classmethod, and getattr on that wrapper does not see function attributes.
    _impl = patched_define_schema.__func__
    setattr(_impl, _SINKS_MARKER, define_schema)
    setattr(patched_define_schema, _SINKS_MARKER, define_schema)
    node_cls.define_schema = patched_define_schema
    return True, ""


def _adapt_eligibility(upstream):
    """Let the upstream eligibility guards accept XPU.

    Upstream hardcodes two CUDA-only checks: `device.type != "cuda"` in both
    guards, and a gate on ck.sol_attn_is_available(), which resolves to a
    CUDA/HIP build here. On XPU both reject every call, so h3_eligible never
    returns True and the DG2 producer below is never reached - the model runs
    dense no matter what tau says.

    Replace both guards: accept xpu, and gate on this module's own kernel probe
    instead of Kitchen's. The CUDA branches are left exactly as upstream wrote
    them, so behaviour there is unchanged.
    """
    import torch
    head_dim = int(getattr(upstream, "HEAD_DIM", 128))
    orig_generic = upstream._ineligible
    orig_h3 = upstream.h3_eligible
    if hasattr(orig_h3, _ELIGIBILITY_MARKER):
        return True, "already adapted"

    def _ineligible(q, k, v, dim_head):
        if q.device.type not in ("cuda", "xpu"):
            return "not on CUDA or XPU"
        if q.device.type == "cuda":
            if not ck.sol_attn_is_available(q.device):
                return "no compiled sol_attn kernel for this GPU"
        elif not xpu_sol_available():
            return "no compiled DG2 sol_attn kernel"
        if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return f"dtype {q.dtype} (kernel takes bf16/fp16)"
        if dim_head != head_dim:
            return f"head_dim {dim_head} != {head_dim}"
        if q.shape != k.shape or q.shape != v.shape:
            return "cross-attention or GQA (kept dense)"
        if k.dtype != q.dtype or v.dtype != q.dtype:
            return f"mixed dtypes {q.dtype}/{k.dtype}/{v.dtype}"
        return None

    def h3_eligible(attn, x, rope_freqs, transformer_options, patch, block_index):
        # comfyui-kjnodes' low-VRAM block hands h over in a list so the attention
        # override can release it right after the qkv GEMM.
        if isinstance(x, list):
            x = x[0]
        n_tokens = x.shape[0]
        if (rope_freqs is None or x.dtype != torch.bfloat16
                or x.device.type not in ("cuda", "xpu")
                or attn.head_dim != head_dim):
            return False
        reason = patch.dense_reason(transformer_options, n_tokens, block_index)
        if reason is None:
            if x.device.type == "cuda":
                if not ck.sol_attn_is_available(x.device):
                    reason = "no compiled sol_attn kernel for this GPU"
            elif patch.vsa:
                # VSA needs 3D cube tiling and a learned coarse branch; the XPU
                # producer is plain block-sparse, so a VSA checkpoint would
                # produce wrong output rather than degrade.
                reason = "VSA needs 3D cube tiling; not supported on XPU"
            elif not xpu_sol_available():
                reason = "no compiled DG2 sol_attn kernel"
        if reason is not None:
            patch.log_once(("dense", n_tokens, reason), f"dense ({n_tokens} tokens): {reason}")
            return False
        if patch.vsa:
            layout = transformer_options.get("minimax_h3_layout")
            if layout is None or layout.seq_len != n_tokens:
                patch.log_once("no_layout", "no H3 layout for this call; running dense")
                return False
        return True

    setattr(h3_eligible, _ELIGIBILITY_MARKER, orig_h3)
    setattr(_ineligible, _ELIGIBILITY_MARKER, orig_generic)
    upstream.h3_eligible = h3_eligible
    upstream._ineligible = _ineligible
    return True, ""


def _adapt_executor(upstream):
    """Route H3 sparse attention through the DG2 kernel on XPU.

    Upstream's h3_sparse_attention builds Q/K/V through comfy_kitchen's chunked
    INT8 producer, which is a CUDA build here, so on XPU the call fails before
    any sparse work happens. This wrapper keeps the upstream body for CUDA and
    hands XPU tensors to xpu_h3_attention, which projects in bf16 and calls the
    DG2 dpas kernel with a route mask.

    VSA is refused rather than forwarded: it needs 3D video-cube tiling and a
    learned coarse branch, neither of which this producer implements, and a
    VSA-distilled checkpoint would produce wrong output instead of raising.
    """
    original = upstream.h3_sparse_attention
    if hasattr(original, _EXECUTOR_MARKER):
        return True, "already adapted"

    def h3_sparse_attention(attn, x, rope_freqs, transformer_options, patch, block_index):
        x_tensor = x[0] if isinstance(x, list) else x
        n_tokens = int(x_tensor.shape[0])
        device_type = x_tensor.device.type
        del x_tensor
        if device_type == "xpu":
            if patch.vsa:
                patch.log_once(("vsa-xpu", n_tokens),
                               f"VSA has no XPU producer; running dense at {n_tokens} tokens")
                return None
            sink, sink_q = patch.sinks(transformer_options, n_tokens)
            out = xpu_h3_attention(attn, x, rope_freqs, patch.tau,
                                   patch.topk_ratio, sink, sink_q)
            if out is not None:
                patch.log_once(("producer-xpu", n_tokens),
                               f"DG2 sparse attention: {n_tokens} tokens")
                return out
            patch.log_once(("producer-xpu-miss", n_tokens),
                           f"DG2 producer declined {n_tokens} tokens; running dense")
            return None
        return original(attn, x, rope_freqs, transformer_options, patch, block_index)

    setattr(h3_sparse_attention, _EXECUTOR_MARKER, original)
    upstream.h3_sparse_attention = h3_sparse_attention
    return True, ""


def _upstream_module():
    # ComfyUI's file loader registers this built-in as nodes_sparse_attention,
    # whereas a normal package import creates a separate module object.
    # Follow the registered node class so its closures use the adapted guards.
    nodes = sys.modules.get("nodes")
    node = getattr(nodes, "NODE_CLASS_MAPPINGS", {}).get("BlockSparseAttention")
    if node is not None:
        module = sys.modules.get(node.__module__)
        if module is None or getattr(module, "BlockSparseAttention", None) is not node:
            raise ValueError("registered sparse node has no owning module")
        expected = Path(nodes.__file__).resolve().parent / "comfy_extras/nodes_sparse_attention.py"
        if Path(module.__file__).resolve() != expected:
            raise ValueError("registered sparse node is not the upstream built-in")
        return module
    from comfy_extras import nodes_sparse_attention
    return nodes_sparse_attention


def apply():
    # The schema and sink adaptations are pure Python and do not depend on the
    # Kitchen sparse API: they rewrite how the node presents its options and how
    # it computes the sink range. Apply them first, so a missing sol_attn only
    # disables the DG2 execution path instead of silently dropping these too.
    upstream = None
    try:
        upstream = _upstream_module()
        patch_cls = upstream.SparseAttnPatch
        node_cls = upstream.BlockSparseAttention
    except (AttributeError, ImportError, OSError, ValueError) as exc:
        return False, f"upstream sparse node is unavailable: {exc}"

    adapted_schema, schema_note = _adapt_node_schema(node_cls)
    adapted_sink, sink_note = _adapt_sinks(patch_cls)
    adapted_elig, elig_note = _adapt_eligibility(upstream)
    if not adapted_elig:
        return False, "eligibility adaptation failed"
    adapted_exec, exec_note = _adapt_executor(upstream)
    if not adapted_exec:
        return False, "executor adaptation failed"
    notes = [n for n in (schema_note, sink_note, exec_note, elig_note) if n]
    if not adapted_schema or not adapted_sink:
        return False, "XPU sparse adaptation failed: " + "; ".join(notes)

    # The eligibility guards above already probe the DG2 kernel, so a missing
    # kernel only leaves the node usable in dense mode - report it as such
    # instead of failing the whole adapter.
    if not xpu_sol_available():
        return False, "DG2 sol kernel unavailable; node stays dense"
    return True, "; ".join(notes)





# ---------------------------------------------------------------------------
# DG2 sparse execution
#
# Upstream routes H3 sparse attention through comfy_kitchen's sol_attn, which
# only registers a CUDA/HIP backend, so on XPU every call is declined and H3
# runs dense. This adapter supplies the missing XPU path: routing is computed
# from bf16 block statistics and the DG2 dpas4 kernel skips the dropped
# blocks. No INT8 carriers are involved -- Q/K/V stay bf16 the whole way,
# which is what makes it faster than dense (the carrier round trip cost more
# than sparsity saved).
_log = logging.getLogger("ComfyUI-OmniXPU")
_XPU_SOL_V2_LIBRARY = str(
    Path(__file__).resolve().parent.parent / "sol_attn_dg2" / "sol_sparse_dg2_v2.pyd"
)
_XPU_SOL_LEGACY_LIBRARY = str(
    Path(__file__).resolve().parent.parent / "sol_attn_dg2" / "sol_sparse_simd16_fold_v.pyd"
)
_XPU_SOL_LIBRARY = _XPU_SOL_V2_LIBRARY
_H3_SPARSE_HEADS_PER_CALL = 14
_xpu_sol = None
_xpu_sol_is_v2 = False
_xpu_sol_tried = False
_xpu_dense_v2 = None
_xpu_dense_v2_tried = False


def _use_sol_v2() -> bool:
    val = os.environ.get("OMNIXPU_SOL_V2", "1").strip().lower()
    return val not in ("", "0", "false", "no", "off")


def _sol_head_chunk(n_tokens: int, *, sliced: bool = False) -> int:
    raw = os.environ.get("OMNIXPU_SOL_HEAD_CHUNK", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    # When head-group sliced QKV actually takes over (freeing ~4.5 GiB peak VRAM),
    # hc=7 splits 14-head groups evenly (7+7, no 2-head remainder chunk) and gives
    # LPT scheduling wider cross-head wave balancing; unsliced long sequences
    # (>49152 tokens) keep hc=4 to trim ~180 MB scratch VRAM.
    if sliced or n_tokens <= 49152:
        return 7
    return 4


def _is_strided_128_aligned(t) -> bool:
    return (
        t.dim() == 4
        and t.stride(3) == 1
        and t.stride(1) % 128 == 0
        and t.stride(2) % 128 == 0
        and (t.size(0) == 1 or t.stride(0) % 128 == 0)
    )


def _reset_xpu_sol_cache():
    global _xpu_sol, _xpu_sol_is_v2, _xpu_sol_tried
    global _xpu_dense_v2, _xpu_dense_v2_tried
    _xpu_sol = None
    _xpu_sol_is_v2 = False
    _xpu_sol_tried = False
    _xpu_dense_v2 = None
    _xpu_dense_v2_tried = False
    _sliced_qkv_logged.clear()


def _use_dense_v2() -> bool:
    val = os.environ.get("OMNIXPU_DENSE_V2", "1").strip().lower()
    return val not in ("", "0", "false", "no", "off")


def load_xpu_dense_v2():
    """Return the zero-copy DG2 v2 dense op (`forward_dense_bf16`), or None."""
    global _xpu_dense_v2, _xpu_dense_v2_tried
    if not _use_dense_v2():
        return None
    if _xpu_dense_v2_tried:
        return _xpu_dense_v2
    _xpu_dense_v2_tried = True
    if not os.path.isfile(_XPU_SOL_V2_LIBRARY):
        return None
    try:
        import torch
        torch.ops.load_library(_XPU_SOL_V2_LIBRARY)
        ns = torch.ops.omni_xpu_sol_attn_v2
        if hasattr(ns, "forward_dense_bf16"):
            _xpu_dense_v2 = ns.forward_dense_bf16
            _log.info("[OmniXPU] Dense attention v2 op loaded (%s)", _XPU_SOL_V2_LIBRARY)
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        _log.warning("[OmniXPU] Dense attention v2 load failed (%s)", exc)
        _xpu_dense_v2 = None
    return _xpu_dense_v2


def _load_xpu_sol():
    """Import the DG2 sparse op (v2 by default, OMNIXPU_SOL_V2=0 for legacy)."""
    global _xpu_sol, _xpu_sol_is_v2, _xpu_sol_tried
    if _xpu_sol_tried:
        return _xpu_sol
    _xpu_sol_tried = True
    try:
        import torch
    except ImportError:
        _xpu_sol = None
        return None

    if _use_sol_v2() and os.path.isfile(_XPU_SOL_V2_LIBRARY):
        try:
            torch.ops.load_library(_XPU_SOL_V2_LIBRARY)
            ns = torch.ops.omni_xpu_sol_attn_v2
            if hasattr(ns, "forward_sol_bf16_into") and hasattr(ns, "forward_sol_bf16"):
                _xpu_sol = ns
                _xpu_sol_is_v2 = True
                _log.info("[OmniXPU] Sol-Attn backend: dg2_v2 (%s)", _XPU_SOL_V2_LIBRARY)
                return _xpu_sol
        except (OSError, AttributeError, RuntimeError) as exc:
            _log.warning(
                "[OmniXPU] Sol-Attn v2 load failed (%s); falling back to legacy", exc
            )

    try:
        torch.ops.load_library(_XPU_SOL_LEGACY_LIBRARY)
        ns = torch.ops.omni_xpu_sol_attn
        if hasattr(ns, "forward_sol_bf16"):
            _xpu_sol = ns
            _xpu_sol_is_v2 = False
            _log.info("[OmniXPU] Sol-Attn backend: legacy (%s)", _XPU_SOL_LEGACY_LIBRARY)
    except (OSError, AttributeError, RuntimeError):
        _xpu_sol = None
        _xpu_sol_is_v2 = False
    return _xpu_sol


def xpu_sol_available() -> bool:
    return _load_xpu_sol() is not None


_sliced_qkv_logged: set[str] = set()


def _use_h3_sliced_qkv() -> bool:
    val = os.environ.get("OMNIXPU_H3_SLICED_QKV", "1").strip().lower()
    return val not in ("", "0", "false", "no", "off")


def _h3_sliced_qkv_min_tokens() -> int:
    raw = os.environ.get("OMNIXPU_H3_SLICED_QKV_MIN_TOKENS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 0:
                return val
        except ValueError:
            pass
    return 16384


def _h3_sliced_qkv_group_heads(n: int = 0) -> int:
    raw = os.environ.get("OMNIXPU_H3_SLICED_QKV_HEADS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    # At >=96k tokens (high-res Pass 2), 7 heads matches the kernel's hc=7 pass
    # size and halves Q/K/V staging (1.23 -> 0.61 GiB) with zero extra passes.
    if n >= 96000:
        return 7
    return _H3_SPARSE_HEADS_PER_CALL


def _chunked_h3_out_proj(out_proj, out):
    """Row-chunk out_proj in-place into `out` when hidden < inner and seq is large.

    Eliminates both the full output tensor (~1.23 GiB at 120k tokens) and the
    full quantized input buffer (~820 MiB), hoisting CastBiasWeightContext once.
    """
    import torch
    import torch.nn.functional as F
    import comfy.model_management as mm
    import comfy.model_prefetch as mp
    import comfy.ops as ops
    import comfy.quant_ops as quant_ops

    n, inner = int(out.shape[0]), int(out.shape[1])
    if (
        n < 65536
        or out.device.type != "xpu"
        or not out.is_contiguous()
        or out.requires_grad
        or torch.is_grad_enabled()
        or mm.in_training
    ):
        return out_proj(out)

    combined_cls = getattr(ops, "CombinedLinear", ())
    w_param = getattr(out_proj, "weight", None)
    if (
        w_param is None
        or isinstance(out_proj, combined_cls)
        or getattr(out_proj, "comfy_force_forward", False)
        or getattr(out_proj, "pre_quant_scale", None) is not None
        or getattr(out_proj, "input_scale", None) is not None
    ):
        return out_proj(out)

    hidden = int(w_param.shape[0])
    if hidden <= 0 or hidden >= inner:
        return out_proj(out)

    qtensor_cls = quant_ops.QuantizedTensor
    use_quant = (
        getattr(out_proj, "layout_type", None) is not None
        and not getattr(out_proj, "_full_precision_mm", False)
        and not getattr(out_proj, "comfy_force_cast_weights", False)
        and len(getattr(out_proj, "weight_function", ())) == 0
        and len(getattr(out_proj, "bias_function", ())) == 0
    )
    quantize_input = quant_ops.QUANT_ALGOS.get(
        getattr(out_proj, "quant_format", None), {}
    ).get("quantize_input", True)
    if use_quant and quantize_input:
        return out_proj(out)

    woq = use_quant and not quantize_input and isinstance(w_param, qtensor_cls)
    if not hasattr(out_proj, "weight_function"):
        ctx = nullcontext((out_proj.weight, out_proj.bias))
    elif woq:
        ctx = ops.CastBiasWeightContext(
            out_proj,
            input=None,
            dtype=w_param.dtype,
            device=out.device,
            bias_dtype=out.dtype,
            offloadable=True,
            compute_dtype=out.dtype,
            want_requant=True,
        )
    else:
        ctx = ops.CastBiasWeightContext(
            out_proj,
            out,
            offloadable=True,
            compute_dtype=out.dtype,
            want_requant=False,
        )

    ops.run_every_op()
    chunk_rows = 16384
    with mp.pause_malloc_graph():
        with ctx as (w, b):
            if woq:
                w = w.to(dtype=out.dtype)
            elif getattr(out_proj, "_full_precision_mm", False) and isinstance(w, qtensor_cls):
                w = w.dequantize()
            flat = out.view(-1)
            for start in range(0, n, chunk_rows):
                stop = min(start + chunk_rows, n)
                y_chunk = F.linear(out[start:stop], w, b)
                flat[start * hidden : stop * hidden].view(stop - start, hidden).copy_(y_chunk)
                del y_chunk
            return flat[: n * hidden].view(n, hidden)


def _slice_row_scale(scale, r0: int, r1: int):
    if scale.ndim >= 1 and scale.shape[0] > 1:
        return scale[r0:r1]
    return scale


def _slice_row_bias(bias, r0: int, r1: int):
    return None if bias is None else bias[r0:r1]


def _dense_attention_backend() -> str:
    """Reuse adapters.attention._backend so dense sliced QKV matches startup config."""
    try:
        from . import attention as attn_adapter

        backend = getattr(attn_adapter, "_backend", None)
        if isinstance(backend, str) and backend:
            return backend.lower()
    except Exception:
        pass
    default_backend = "torch" if sys.platform == "win32" else "auto"
    return os.environ.get("OMNI_ATTN_BACKEND", default_backend).lower()


def _can_use_fused_convrot(oi8, x_t, convrot: bool, gs: int) -> bool:
    """Honor omni_xpu_kernel.int8._can_use_dg2_convrot_fused (incl. OMNIXPU_DG2_CONVROT_FUSED=0)."""
    if not convrot or not hasattr(oi8, "quantize_int8_convrot_fused"):
        return False
    can_fused = getattr(oi8, "_can_use_dg2_convrot_fused", None)
    get_native = getattr(oi8, "_get_native", None)
    if callable(can_fused) and callable(get_native):
        return bool(can_fused(x_t, get_native(), convrot, gs))
    return (
        os.environ.get("OMNIXPU_DG2_CONVROT_FUSED", "1") != "0"
        and gs in (64, 256)
        and int(x_t.shape[1]) <= 16384
    )


def xpu_h3_sliced_qkv_attention(
    attn,
    x,
    rope_freqs,
    *,
    sparse: bool = False,
    tau: float = 1.0,
    topk_ratio: float = 0.0,
    sink_blocks=(0, 0),
    sink_q=(0, 0),
):
    """Head-group sliced QKV projection + DG2 v2 zero-copy attention for MiniMax H3.

    Pre-quantizes (and fuses ConvRot on) input `x` once into INT8 (~0.59 GiB at
    T=118576), immediately frees the BF16 input (~1.19 GiB), then projects only
    `group_heads` (default 14) heads of Q/K/V at a time (~1.19 GiB vs 4.75 GiB
    full QKV), applies RoPE in place, and writes directly into `out` via
    `forward_sol_bf16_into`. Matches the un-sliced INT8 path to within the
    bf16 accumulation-order difference of smaller GEMMs (see note below), while
    cutting peak activation VRAM by ~3.3-4.5 GiB.

    Note: slicing splits one (N=21504) GEMM into several smaller ones, so the
    oneDNN kernel may pick a different K-blocking and accumulate in a different
    fp32 order. The resulting bf16 difference is tiny, but sparse routing is a
    binary keep/drop decision per block, so a borderline block can flip. Compare
    outputs with OMNIXPU_H3_SLICED_QKV=0 before treating them as identical.

    Returns None without consuming `x` if ineligible, so callers can fall back
    seamlessly. Disable with OMNIXPU_H3_SLICED_QKV=0.
    """
    if not _use_h3_sliced_qkv():
        return None

    import torch
    import comfy.model_management as mm
    import comfy.model_prefetch
    import comfy.ops
    import comfy.quant_ops

    if torch.is_grad_enabled() or mm.in_training:
        return None

    x_peek = x[0] if isinstance(x, list) and len(x) == 1 else x
    if not isinstance(x_peek, torch.Tensor):
        return None
    if (
        x_peek.device.type != "xpu"
        or x_peek.dtype != torch.bfloat16
        or x_peek.ndim != 2
        or x_peek.requires_grad
    ):
        return None

    n, hidden = int(x_peek.shape[0]), int(x_peek.shape[1])
    if n < _h3_sliced_qkv_min_tokens() or ((n + 63) // 64) > 65535:
        return None

    heads = getattr(attn, "heads", 0)
    head_dim = getattr(attn, "head_dim", 0)
    if head_dim != 128 or heads <= 0:
        return None
    inner = heads * head_dim

    if not sparse:
        if not _use_dense_v2():
            if "skip_dense_v2" not in _sliced_qkv_logged:
                _sliced_qkv_logged.add("skip_dense_v2")
                _log.info(
                    "[OmniXPU] H3 sliced QKV attention (dense) skipped: OMNIXPU_DENSE_V2 disabled"
                )
            return None
        backend = _dense_attention_backend()
        if backend != "esimd":
            if "skip_dense_backend" not in _sliced_qkv_logged:
                _sliced_qkv_logged.add("skip_dense_backend")
                _log.info(
                    "[OmniXPU] H3 sliced QKV attention (dense) skipped: attention backend=%s "
                    "(requires OMNI_ATTN_BACKEND=esimd)",
                    backend,
                )
            return None

    qkv_proj = getattr(attn, "qkv_proj", None)
    if qkv_proj is None:
        return None
    if (
        getattr(qkv_proj, "_full_precision_mm", False)
        or getattr(qkv_proj, "comfy_force_cast_weights", False)
        or len(getattr(qkv_proj, "weight_function", ())) != 0
        or len(getattr(qkv_proj, "bias_function", ())) != 0
        or getattr(qkv_proj, "pre_quant_scale", None) is not None
        or getattr(qkv_proj, "quant_format", None) != "int8_tensorwise"
        or getattr(qkv_proj, "layout_type", None) != "TensorWiseINT8Layout"
        or not isinstance(getattr(qkv_proj, "weight", None), comfy.quant_ops.QuantizedTensor)
    ):
        return None

    ns = _load_xpu_sol()
    if ns is None or not _xpu_sol_is_v2:
        return None

    try:
        from omni_xpu_kernel import int8 as oi8
    except ImportError:
        return None
    if not (hasattr(oi8, "int8_linear_prequantized") and hasattr(oi8, "quantize_int8_rowwise")):
        return None

    device = x_peek.device
    dtype = x_peek.dtype
    scale_f = float(head_dim) ** -0.5
    head_chunk = _sol_head_chunk(n, sliced=True)
    group_heads = min(heads, _h3_sliced_qkv_group_heads(n))
    rot = rope_freqs.shape[-3] * 2 if rope_freqs is not None else 0
    if sparse:
        params = (
            float(tau),
            float(topk_ratio),
            scale_f,
            int(sink_blocks[0]),
            int(sink_blocks[1]),
            int(sink_q[0]),
            int(sink_q[1]),
        )
    else:
        params = (0.0, 1.0, scale_f, 0, 0, 0, 0)

    del x_peek
    comfy.ops.run_every_op()

    with comfy.model_prefetch.pause_malloc_graph():
        with comfy.ops.CastBiasWeightContext(
            qkv_proj,
            input=None,
            dtype=dtype,
            device=device,
            bias_dtype=dtype,
            offloadable=True,
            compute_dtype=dtype,
            want_requant=True,
        ) as (weight, bias):
            if (
                not isinstance(weight, comfy.quant_ops.QuantizedTensor)
                or getattr(weight, "_layout_cls", None) != "TensorWiseINT8Layout"
                or getattr(weight._params, "transposed", False)
            ):
                return None
            qdata = getattr(weight, "_qdata", None)
            w_scale = getattr(weight._params, "scale", None)
            if (
                not isinstance(qdata, torch.Tensor)
                or not isinstance(w_scale, torch.Tensor)
                or qdata.dtype != torch.int8
                or qdata.ndim != 2
                or tuple(qdata.shape) != (inner * 3, hidden)
                or qdata.device != device
                or (w_scale.ndim >= 1 and w_scale.shape[0] not in (1, inner * 3))
                or (bias is not None and (bias.ndim != 1 or bias.shape[0] != inner * 3))
            ):
                return None
            convrot = bool(getattr(weight._params, "convrot", False))
            gs = int(getattr(weight._params, "convrot_groupsize", 256))
            if convrot and hidden % gs != 0:
                return None

            # Committed to sliced path: consume list input now so BF16 h can be freed immediately.
            x_t = x.pop() if isinstance(x, list) else x
            x = None
            if not x_t.is_contiguous():
                x_t = x_t.contiguous()

            if convrot:
                if _can_use_fused_convrot(oi8, x_t, convrot, gs):
                    try:
                        x_int8, x_scale = oi8.quantize_int8_convrot_fused(x_t, gs)
                    except RuntimeError:
                        rotated = oi8.rotate_convrot(x_t, gs)
                        del x_t
                        x_int8, x_scale = oi8.quantize_int8_rowwise(rotated)
                        del rotated
                    else:
                        del x_t
                else:
                    rotated = oi8.rotate_convrot(x_t, gs)
                    del x_t
                    x_int8, x_scale = oi8.quantize_int8_rowwise(rotated)
                    del rotated
            else:
                x_int8, x_scale = oi8.quantize_int8_rowwise(x_t)
                del x_t

            qw = mm.cast_to(attn.q_norm.weight, device=device) if rope_freqs is not None else None
            kw = mm.cast_to(attn.k_norm.weight, device=device) if rope_freqs is not None else None

            out = torch.empty((1, n, heads, head_dim), dtype=dtype, device=device)

            for start in range(0, heads, group_heads):
                stop = min(start + group_heads, heads)
                gh = stop - start
                d0, d1 = start * head_dim, stop * head_dim

                q_g = oi8.int8_linear_prequantized(
                    x_int8,
                    x_scale,
                    qdata[d0:d1],
                    _slice_row_scale(w_scale, d0, d1),
                    _slice_row_bias(bias, d0, d1),
                    out_dtype=dtype,
                ).view(1, n, gh, head_dim)
                k_g = oi8.int8_linear_prequantized(
                    x_int8,
                    x_scale,
                    qdata[inner + d0 : inner + d1],
                    _slice_row_scale(w_scale, inner + d0, inner + d1),
                    _slice_row_bias(bias, inner + d0, inner + d1),
                    out_dtype=dtype,
                ).view(1, n, gh, head_dim)
                v_g = oi8.int8_linear_prequantized(
                    x_int8,
                    x_scale,
                    qdata[2 * inner + d0 : 2 * inner + d1],
                    _slice_row_scale(w_scale, 2 * inner + d0, 2 * inner + d1),
                    _slice_row_bias(bias, 2 * inner + d0, 2 * inner + d1),
                    out_dtype=dtype,
                ).view(1, n, gh, head_dim)

                if stop == heads:
                    del x_int8, x_scale

                if rope_freqs is not None:
                    comfy.quant_ops.ck.rms_rope_split_half_(
                        q_g,
                        k_g,
                        rope_freqs,
                        qw,
                        kw,
                        epsilon=attn.q_norm.eps,
                        rot_dim=rot,
                    )
                else:
                    q_g = attn.q_norm(q_g)
                    k_g = attn.k_norm(k_g)

                ns.forward_sol_bf16_into(
                    q_g, k_g, v_g, out[:, :, start:stop], *params, head_chunk
                )
                del q_g, k_g, v_g

        route_tag = "sparse" if sparse else "dense"
        if route_tag not in _sliced_qkv_logged:
            _sliced_qkv_logged.add(route_tag)
            _log.info(
                "[OmniXPU] H3 sliced QKV attention (%s): heads=%d group=%d seq=%d hc=%d",
                route_tag,
                heads,
                group_heads,
                n,
                head_chunk,
            )

    out = out.view(n, inner)
    return _chunked_h3_out_proj(attn.out_proj, out)


def xpu_h3_attention(attn, x, rope_freqs, tau, topk_ratio,
                     sink_blocks=(0, 0), sink_q=(0, 0)):
    """H3 block attention on XPU: project Q/K/V in bf16, route, sparse-run.

    Mirrors h3_sparse_attention's contract (returns out_proj(h)), but keeps
    Q/K/V in bf16 instead of streaming them into INT8 carriers. Note: the DG2
    v2 kernel has no token_aug/extra_tokens parameter (unlike CUDA sol_attn).

    sink_blocks: key blocks (conditioning rows) every query attends exactly.
    sink_q:      query blocks that attend EVERYTHING exactly.
    Both are mandatory for a Ref2VA model -- the reference rows are the
    conditioning, so routing them away makes the output drift and blur.
    """
    sliced = xpu_h3_sliced_qkv_attention(
        attn,
        x,
        rope_freqs,
        sparse=True,
        tau=tau,
        topk_ratio=topk_ratio,
        sink_blocks=sink_blocks,
        sink_q=sink_q,
    )
    if sliced is not None:
        return sliced
    import torch
    import comfy.model_management
    ns = _load_xpu_sol()
    if ns is None:
        return None
    if isinstance(x, list):
        # Mirror comfyui-kjnodes' low-VRAM contract: pop h so it can be freed
        # immediately after qkv_proj, saving ~1.1-1.6 GiB peak VRAM during attention.
        x = x.pop()
    heads, head_dim = attn.heads, attn.head_dim
    n = x.shape[0]
    device = x.device
    # Upstream wraps the whole producer in pause_malloc_graph(). This path
    # allocates large temporaries (score matrix, routes, packed buffers) that
    # depend on the routing outcome, so they must not be recorded into the
    # malloc graph -- a replay would point them at stale VA ranges.
    with comfy.model_prefetch.pause_malloc_graph():
        qkv = attn.qkv_proj(x)
        del x
        q, k, v = qkv.split(heads * head_dim, dim=-1)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=device)
        # the fused RMSNorm+RoPE bridge the dense path uses
        q = q.view(1, n, heads, head_dim)
        k = k.view(1, n, heads, head_dim)
        comfy.quant_ops.ck.rms_rope_split_half_(
            q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps,
            rot_dim=rope_freqs.shape[-3] * 2)
        v = v.view(1, n, heads, head_dim)
        params = (float(tau), float(topk_ratio), float(head_dim) ** -0.5,
                  int(sink_blocks[0]), int(sink_blocks[1]),
                  int(sink_q[0]), int(sink_q[1]))
        if _xpu_sol_is_v2:
            head_chunk = _sol_head_chunk(n, sliced=False)
            out = q.new_empty((1, n, heads, head_dim))
            if heads <= _H3_SPARSE_HEADS_PER_CALL:
                qv = q if _is_strided_128_aligned(q) else q.contiguous()
                kv = k if _is_strided_128_aligned(k) else k.contiguous()
                vv = v if _is_strided_128_aligned(v) else v.contiguous()
                ns.forward_sol_bf16_into(qv, kv, vv, out, *params, head_chunk)
            else:
                # v2 原生支持任意 128 对齐 stride，直接零拷贝读写分头视图，省去 .contiguous()/.copy_() 拷贝与峰值显存。
                for start in range(0, heads, _H3_SPARSE_HEADS_PER_CALL):
                    stop = min(start + _H3_SPARSE_HEADS_PER_CALL, heads)
                    qs = q[:, :, start:stop]
                    ks = k[:, :, start:stop]
                    vs = v[:, :, start:stop]
                    os_ = out[:, :, start:stop]
                    if not _is_strided_128_aligned(qs):
                        qs = qs.contiguous()
                    if not _is_strided_128_aligned(ks):
                        ks = ks.contiguous()
                    if not _is_strided_128_aligned(vs):
                        vs = vs.contiguous()
                    ns.forward_sol_bf16_into(qs, ks, vs, os_, *params, head_chunk)
        elif heads <= _H3_SPARSE_HEADS_PER_CALL:
            out = ns.forward_sol_bf16(q.contiguous(), k.contiguous(),
                                      v.contiguous(), *params)
        else:
            # 先切头再转连续布局，避免同时持有全部头的 Q/K/V 副本。
            out = q.new_empty((1, n, heads, head_dim))
            for start in range(0, heads, _H3_SPARSE_HEADS_PER_CALL):
                stop = min(start + _H3_SPARSE_HEADS_PER_CALL, heads)
                out[:, :, start:stop].copy_(ns.forward_sol_bf16(
                    q[:, :, start:stop].contiguous(), k[:, :, start:stop].contiguous(),
                    v[:, :, start:stop].contiguous(), *params))
        del q, k, v, qkv
    out = out.view(n, heads * head_dim)
    return attn.out_proj(out)

__all__ = [
    "apply",
    "xpu_sol_available",
    "xpu_h3_attention",
    "xpu_h3_sliced_qkv_attention",
    "load_xpu_dense_v2",
    "_is_strided_128_aligned",
    "_sol_head_chunk",
    "_use_h3_sliced_qkv",
]