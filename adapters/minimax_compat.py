"""Compatibility bridges for MiniMax H3 ecosystem nodes."""

import functools
import logging
import os
from contextlib import nullcontext

log = logging.getLogger("ComfyUI-OmniXPU")

_PATCH_MARKER = "_omnixpu_minimax_final_layer_compat"
_UNITS_MARKER = "_omnixpu_minimax_dynamic_units_compat"
_TE_PATCH_MARKER = "_omnixpu_te_cpu_fallback"
_TIME_EMB_MARKER = "_omnixpu_minimax_time_emb_compat"
_MOD_ROW_MARKER = "_omnixpu_minimax_mod_row_compat"


_PACK_MARKER = "_omnixpu_minimax_embed_pack_compat"
_SLICED_QKV_RUN_BLOCKS_MARKER = "_omnixpu_minimax_sliced_qkv_run_blocks"
_SLICED_DENSE_ATTN_MARKER = "_omnixpu_minimax_sliced_dense_attn"
_CHUNKED_MLP_MARKER = "_omnixpu_minimax_chunked_mlp"
_KJ_CHUNKED_MLP_MARKER = "_omnixpu_kj_chunked_mlp"
_H3_MLP_MIN_ACTIVATION_BYTES = 1024 ** 3
_H3_MLP_DEFAULT_CHUNK_MIB = 512
_H3_MLP_ROW_ALIGNMENT = 1024
_DISABLED_ENV = ("", "0", "false", "no", "off")


def _use_h3_chunked_mlp() -> bool:
    return os.environ.get("OMNIXPU_H3_CHUNKED_MLP", "1").strip().lower() not in _DISABLED_ENV


def _h3_mlp_chunk_bytes() -> int:
    raw = os.environ.get("OMNIXPU_H3_MLP_CHUNK_MIB", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 64:
                return val * (1024 ** 2)
        except ValueError:
            pass
    return _H3_MLP_DEFAULT_CHUNK_MIB * (1024 ** 2)


def apply():
    # 0. MiniMaxH3Model._embed_and_pack XPU boolean mask crash avoidance (PyTorch 2.15 XPU index_put bug)
    try:
        import inspect
        import re
        import textwrap
        import comfy.ldm.minimax.model as mmm
        target_cls = getattr(mmm, "MiniMaxH3Model", None) or getattr(mmm, "MiniMaxH3", None)
        orig_pack = getattr(target_cls, "_embed_and_pack", None) if target_cls is not None else None
        if orig_pack is not None and not getattr(orig_pack, _PACK_MARKER, False):
            src = textwrap.dedent(inspect.getsource(orig_pack))
            pat_v = re.compile(
                r"^([ \t]*)all_video_rows\[~img_update\]\s*=\s*cond_video_rows[ \t]*\r?\n"
                r"\1all_video_rows\[img_update\]\s*=\s*video_rows[ \t]*$",
                re.MULTILINE,
            )
            pat_a = re.compile(
                r"^([ \t]*)all_audio_rows\[~audio_update\]\s*=\s*cond_audio_rows[ \t]*\r?\n"
                r"\1all_audio_rows\[audio_update\]\s*=\s*audio_rows[ \t]*$",
                re.MULTILINE,
            )

            def _replace_v(m):
                ind = m.group(1)
                return (
                    f"{ind}if device.type == \"xpu\":\n"
                    f"{ind}    all_video_rows.index_copy_(0, torch.nonzero(~img_update).reshape(-1), cond_video_rows)\n"
                    f"{ind}    all_video_rows.index_copy_(0, torch.nonzero(img_update).reshape(-1), video_rows)\n"
                    f"{ind}else:\n"
                    f"{ind}    all_video_rows[~img_update] = cond_video_rows\n"
                    f"{ind}    all_video_rows[img_update] = video_rows"
                )

            def _replace_a(m):
                ind = m.group(1)
                return (
                    f"{ind}if device.type == \"xpu\":\n"
                    f"{ind}    all_audio_rows.index_copy_(0, torch.nonzero(~audio_update).reshape(-1), cond_audio_rows)\n"
                    f"{ind}    all_audio_rows.index_copy_(0, torch.nonzero(audio_update).reshape(-1), audio_rows)\n"
                    f"{ind}else:\n"
                    f"{ind}    all_audio_rows[~audio_update] = cond_audio_rows\n"
                    f"{ind}    all_audio_rows[audio_update] = audio_rows"
                )

            src_mod, count_v = pat_v.subn(_replace_v, src)
            src_mod, count_a = pat_a.subn(_replace_a, src_mod)
            if count_v == 1 and count_a == 1:
                g = mmm.__dict__.copy()
                l = {}
                exec(src_mod, g, l)
                setattr(l["_embed_and_pack"], _PACK_MARKER, True)
                target_cls._embed_and_pack = l["_embed_and_pack"]
                log.info("[OmniXPU] MiniMax H3 _embed_and_pack safe XPU index_copy applied")
            else:
                log.warning(
                    "[OmniXPU] MiniMax H3 _embed_and_pack mask pattern mismatch "
                    "(video=%d, audio=%d); safe XPU index_copy NOT applied",
                    count_v, count_a,
                )
    except Exception as exc:
        log.warning("[OmniXPU] MiniMax H3 _embed_and_pack compat skipped: %s", exc)

    # 0b. MiniMaxH3Model._time_embedding & _mod_row safe XPU embedding lookup (PyTorch 2.15 XPU 2D index bug)
    try:
        import torch
        import torch.nn.functional as F
        import comfy.ldm.minimax.model as mmm
        import comfy.model_management as mm

        target_cls = getattr(mmm, "MiniMaxH3Model", None) or getattr(mmm, "MiniMaxH3", None)
        orig_time_emb = getattr(target_cls, "_time_embedding", None) if target_cls is not None else None
        if orig_time_emb is not None and not getattr(orig_time_emb, _TIME_EMB_MARKER, False):
            def _safe_time_embedding(self, unique_t, device, dtype):
                if getattr(self, "use_adaln_curves", False) and device.type == "xpu":
                    t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
                    table = mm.cast_to(self.adaln_t_table, device=device)
                    pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)
                    i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
                    b0 = F.embedding(i0, table)
                    b1 = F.embedding(i0 + 1, table)
                    return torch.lerp(b0, b1, (pos - i0).unsqueeze(1))
                return orig_time_emb(self, unique_t, device, dtype)

            setattr(_safe_time_embedding, _TIME_EMB_MARKER, True)
            target_cls._time_embedding = _safe_time_embedding
            log.info("[OmniXPU] MiniMax H3 _time_embedding safe XPU embedding lookup applied")

        orig_mod_row = getattr(mmm, "_mod_row", None)
        if orig_mod_row is not None and not getattr(orig_mod_row, _MOD_ROW_MARKER, False):
            def _safe_mod_row(vecs, row, dtype):
                if isinstance(row, torch.Tensor) and vecs.device.type == "xpu" and vecs.ndim == 2:
                    return F.embedding(row.long(), vecs).to(dtype)
                return orig_mod_row(vecs, row, dtype)

            setattr(_safe_mod_row, _MOD_ROW_MARKER, True)
            mmm._mod_row = _safe_mod_row
            log.info("[OmniXPU] MiniMax H3 _mod_row safe XPU embedding lookup applied")
    except Exception as exc:
        log.warning("[OmniXPU] MiniMax H3 _time_embedding/_mod_row compat skipped: %s", exc)

    # 1. FinalLayer.forward compatibility for legacy 4-arg callers (e.g., TE-Speed-MiniMaxH3)
    try:
        import comfy.ldm.minimax.model as mmm
        orig = getattr(mmm.FinalLayer, "forward", None)
        if orig is not None and not getattr(orig, _PATCH_MARKER, False):
            @functools.wraps(orig)
            def forward(self, x, t_emb, video_seg, audio_seg, sigma=None, sample_sigmas=None, shifts=None, *args, **kwargs):
                # Precompiled acceleration nodes (e.g., TE-Speed-MiniMaxH3) invoke FinalLayer.forward
                # with the legacy 4 positional arguments (x, t_emb, video_seg, audio_seg).
                # For standard MiniMax H3 models (n == 1), sigma, sample_sigmas and shifts are unused.
                return orig(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, shifts, *args, **kwargs)

            setattr(forward, _PATCH_MARKER, True)
            mmm.FinalLayer.forward = forward
            log.info("[OmniXPU] MiniMax H3 FinalLayer 4-arg legacy compatibility applied")
    except Exception as exc:
        log.warning("[OmniXPU] MiniMax H3 FinalLayer compat skipped: %s", exc)

    # 2. DynamicVRAM unit segmentation for MiniMaxH3
    try:
        import comfy.model_base as mb
        if hasattr(mb, "MiniMaxH3") and not getattr(mb.MiniMaxH3, _UNITS_MARKER, False):
            def get_dynamic_vram__units(self):
                diffusion_model = getattr(self, "diffusion_model", None)
                blocks = getattr(diffusion_model, "blocks", None)
                if blocks is not None:
                    return list(blocks), []
                return [], []

            setattr(mb.MiniMaxH3, _UNITS_MARKER, True)
            mb.MiniMaxH3.get_dynamic_vram__units = get_dynamic_vram__units
            log.info("[OmniXPU] MiniMax H3 DynamicVRAM units registered")
    except Exception as exc:
        log.warning("[OmniXPU] MiniMax H3 DynamicVRAM units skipped: %s", exc)

    # 3. Safe CPU caching for TE-Speed-MiniMaxH3 on 16GB cards
    try:
        import sys
        for mod in list(sys.modules.values()):
            te_cls = getattr(mod, "TESpeedMiniMaxH3", None)
            if te_cls is not None:
                orig_patch = getattr(te_cls, "patch", None)
                if orig_patch is not None and not getattr(orig_patch, _TE_PATCH_MARKER, False):
                    @functools.wraps(orig_patch)
                    def te_patch(self, model, processing_control_value, processing_percent_1, processing_percent_2, mcs, device, mode):
                        if device == "gpu":
                            log.info("[OmniXPU] Routing TE-Speed cache device to CPU to avoid VRAM overcommit on A770 16GB")
                            device = "cpu"
                        return orig_patch(self, model, processing_control_value, processing_percent_1, processing_percent_2, mcs, device, mode)

                    setattr(te_patch, _TE_PATCH_MARKER, True)
                    te_cls.patch = te_patch
                    log.info("[OmniXPU] TE-Speed-MiniMaxH3 safe CPU caching adapter applied")
                    break
    except Exception as exc:
        log.warning("[OmniXPU] TE-Speed safe CPU caching adapter skipped: %s", exc)

    _kj_mlp_patched = [False]
    _run_chunked_mlp_ref = [None]

    def _patch_kj_chunked_mlp():
        if _kj_mlp_patched[0] or _run_chunked_mlp_ref[0] is None:
            return
        import sys
        import types

        for mod in list(sys.modules.values()):
            if not isinstance(mod, types.ModuleType):
                continue
            ns = getattr(mod, "__dict__", None)
            if not isinstance(ns, dict):
                continue
            orig_kj = ns.get("minimax_mlp_chunked_forward")
            if callable(orig_kj) and ns.get("MiniMaxChunkFeedForward") is not None:
                if getattr(orig_kj, _KJ_CHUNKED_MLP_MARKER, False):
                    _kj_mlp_patched[0] = True
                    return

                @functools.wraps(orig_kj)
                def _wrapped_kj_mlp_chunked(self_mod, x):
                    return _run_chunked_mlp_ref[0](self_mod, x, orig_kj)

                setattr(_wrapped_kj_mlp_chunked, _KJ_CHUNKED_MLP_MARKER, True)
                mod.minimax_mlp_chunked_forward = _wrapped_kj_mlp_chunked
                _kj_mlp_patched[0] = True
                log.info(
                    "[OmniXPU] MiniMax H3 KJNodes chunked MLP hoisted to single cast per block "
                    "(disable with OMNIXPU_H3_CHUNKED_MLP=0)"
                )
                return

    # 4. Head-group sliced QKV for MiniMax H3 dense DiT blocks (eliminates 4.75 GiB full QKV allocation)
    try:
        import comfy.ldm.minimax.model as mmm
        from .sparse_attention import xpu_h3_sliced_qkv_attention, _use_h3_sliced_qkv

        target_cls = getattr(mmm, "MiniMaxH3Model", None) or getattr(mmm, "MiniMaxH3", None)
        orig_run_blocks = getattr(target_cls, "_run_blocks", None) if target_cls is not None else None
        if orig_run_blocks is not None and not getattr(orig_run_blocks, _SLICED_QKV_RUN_BLOCKS_MARKER, False):
            def _make_sliced_dense_forward(attn_mod, orig_fwd):
                def _sliced_dense_forward(x, rope_freqs=None, transformer_options={}):
                    if _use_h3_sliced_qkv():
                        # Delegate all eligibility checks (layout, dtype, device, token
                        # threshold, backend) to xpu_h3_sliced_qkv_attention; blocks that
                        # route to sparse are intercepted earlier by patches_replace, so
                        # reaching blk.attn.forward means this block is executing dense.
                        out = xpu_h3_sliced_qkv_attention(
                            attn_mod, x, rope_freqs, sparse=False
                        )
                        if out is not None:
                            return out
                    return orig_fwd(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

                setattr(_sliced_dense_forward, _SLICED_DENSE_ATTN_MARKER, True)
                return _sliced_dense_forward

            @functools.wraps(orig_run_blocks)
            def _run_blocks_with_sliced_dense(self, h, t_emb, mod_segments, layout, transformer_options):
                _patch_kj_chunked_mlp()
                if not _use_h3_sliced_qkv() or getattr(h.device, "type", None) != "xpu":
                    return orig_run_blocks(self, h, t_emb, mod_segments, layout, transformer_options)
                # Note: temporary instance-level attn_mod.forward swap is not thread-safe
                # across concurrent forwards on the same model instance and relies on
                # ComfyUI's serialized execution per model.
                saved = []
                for blk in self.blocks:
                    attn_mod = getattr(blk, "attn", None)
                    if attn_mod is None:
                        continue
                    orig_fwd = attn_mod.forward
                    if getattr(orig_fwd, _SLICED_DENSE_ATTN_MARKER, False):
                        continue
                    in_dict = "forward" in attn_mod.__dict__
                    saved.append((attn_mod, in_dict, attn_mod.__dict__.get("forward")))
                    attn_mod.forward = _make_sliced_dense_forward(attn_mod, orig_fwd)
                try:
                    return orig_run_blocks(self, h, t_emb, mod_segments, layout, transformer_options)
                finally:
                    for attn_mod, in_dict, raw_fwd in saved:
                        if in_dict:
                            attn_mod.__dict__["forward"] = raw_fwd
                        else:
                            attn_mod.__dict__.pop("forward", None)

            setattr(_run_blocks_with_sliced_dense, _SLICED_QKV_RUN_BLOCKS_MARKER, True)
            target_cls._run_blocks = _run_blocks_with_sliced_dense
            log.info("[OmniXPU] MiniMax H3 head-group sliced QKV dense hook applied (disable with OMNIXPU_H3_SLICED_QKV=0)")
    except Exception as exc:
        log.warning("[OmniXPU] MiniMax H3 sliced QKV dense hook skipped: %s", exc)

    # 5. Token-chunked MLP for MiniMax H3 blocks (eliminates ~6-9 GiB full fc1+swiglu activation peak
    # and hoists CastBiasWeightContext once per block instead of re-casting LoRA weights per chunk)
    try:
        import torch
        import torch.nn.functional as F
        import comfy.ldm.minimax.model as mmm
        import comfy.model_management as mm
        import comfy.model_prefetch as mp
        import comfy.ops as ops
        import comfy.quant_ops as quant_ops

        mlp_cls = getattr(mmm, "MLP", None)
        orig_mlp_forward = getattr(mlp_cls, "forward", None) if mlp_cls is not None else None
        if orig_mlp_forward is not None and not getattr(orig_mlp_forward, _CHUNKED_MLP_MARKER, False):
            chunked_mlp_logged = [False]
            fused_swiglu_bf16 = None
            try:
                from omni_xpu_kernel import int8 as _oi8
                _native = _oi8._get_native() if hasattr(_oi8, "_get_native") else None
                fused_swiglu_bf16 = getattr(_native, "fused_silu_mul_exact_bf16", None)
            except Exception:
                fused_swiglu_bf16 = None

            def _linear_ctx(linear, x, weight_only_quant):
                if not hasattr(linear, "weight_function"):
                    return nullcontext((linear.weight, linear.bias))
                if weight_only_quant:
                    return ops.CastBiasWeightContext(
                        linear,
                        input=None,
                        dtype=linear.weight.dtype,
                        device=x.device,
                        bias_dtype=x.dtype,
                        offloadable=True,
                        compute_dtype=x.dtype,
                        want_requant=True,
                    )
                return ops.CastBiasWeightContext(
                    linear,
                    x,
                    offloadable=True,
                    compute_dtype=x.dtype,
                    want_requant=False,
                )

            def _run_chunked_mlp(self, x, fallback):
                if (
                    not _use_h3_chunked_mlp()
                    or not isinstance(x, torch.Tensor)
                    or x.device.type != "xpu"
                    or x.ndim != 2
                    or x.shape[0] <= 0
                    or x.requires_grad
                    or mm.in_training
                ):
                    return fallback(self, x)

                fc1 = self.fc1
                fc2 = self.fc2
                combined_cls = getattr(ops, "CombinedLinear", ())
                if (
                    isinstance(fc1, combined_cls)
                    or isinstance(fc2, combined_cls)
                    or getattr(fc1, "comfy_force_forward", False)
                    or getattr(fc2, "comfy_force_forward", False)
                    or getattr(fc1, "pre_quant_scale", None) is not None
                    or getattr(fc2, "pre_quant_scale", None) is not None
                    or getattr(fc1, "input_scale", None) is not None
                    or getattr(fc2, "input_scale", None) is not None
                ):
                    return fallback(self, x)

                w1_param = getattr(fc1, "weight", None)
                w2_param = getattr(fc2, "weight", None)
                if w1_param is None or w2_param is None:
                    return fallback(self, x)

                # Nesting two CastBiasWeightContexts is safe when both modules
                # share a prefetched block unit (non-overlapping VBAR/cast slots)
                # or are already resident on-device without VBAR offload.
                both_prefetched = hasattr(fc1, "_prefetch") and hasattr(fc2, "_prefetch")
                both_resident = (
                    not hasattr(fc1, "_v")
                    and not hasattr(fc2, "_v")
                    and w1_param.device == x.device
                    and w2_param.device == x.device
                )
                if not (both_prefetched or both_resident):
                    return fallback(self, x)

                rows = x.shape[0]
                fc1_out = w1_param.shape[0]
                row_bytes = fc1_out * x.element_size()
                if rows * row_bytes <= _H3_MLP_MIN_ACTIVATION_BYTES:
                    return fallback(self, x)

                raw_rows = max(1, _h3_mlp_chunk_bytes() // row_bytes)
                chunk_rows = (
                    (raw_rows // _H3_MLP_ROW_ALIGNMENT) * _H3_MLP_ROW_ALIGNMENT
                    if raw_rows >= _H3_MLP_ROW_ALIGNMENT
                    else raw_rows
                )
                if rows <= chunk_rows:
                    return fallback(self, x)

                qtensor_cls = quant_ops.QuantizedTensor
                fc1_use_quant = (
                    getattr(fc1, "layout_type", None) is not None
                    and not getattr(fc1, "_full_precision_mm", False)
                    and not getattr(fc1, "comfy_force_cast_weights", False)
                    and len(getattr(fc1, "weight_function", ())) == 0
                    and len(getattr(fc1, "bias_function", ())) == 0
                )
                fc1_quantize_input = quant_ops.QUANT_ALGOS.get(
                    getattr(fc1, "quant_format", None), {}
                ).get("quantize_input", True)
                if fc1_use_quant and fc1_quantize_input:
                    return fallback(self, x)

                fc1_woq = fc1_use_quant and not fc1_quantize_input and isinstance(w1_param, qtensor_cls)
                fc2_fused = (
                    isinstance(w2_param, qtensor_cls)
                    and not getattr(fc2, "_full_precision_mm", False)
                    and not getattr(fc2, "comfy_force_cast_weights", False)
                    and len(getattr(fc2, "weight_function", ())) == 0
                    and len(getattr(fc2, "bias_function", ())) == 0
                )

                # Overwrite the normed temporary `x` in place when dimensions match,
                # matching DiTBlock/RefinerBlock ownership and saving ~1.2 GiB at 120k tokens.
                in_place = not torch.is_grad_enabled() and x.shape[1] == w2_param.shape[0]

                ops.run_every_op()
                with mp.pause_malloc_graph():
                    with _linear_ctx(fc1, x, fc1_woq) as (w1, b1), _linear_ctx(fc2, x, fc2_fused) as (w2, b2):
                        if fc1_woq:
                            w1 = w1.to(dtype=x.dtype)
                        elif getattr(fc1, "_full_precision_mm", False) and isinstance(w1, qtensor_cls):
                            w1 = w1.dequantize()
                        if fc2_fused:
                            w2 = w2.to(dtype=x.dtype)
                        elif getattr(fc2, "_full_precision_mm", False) and isinstance(w2, qtensor_cls):
                            w2 = w2.dequantize()

                        use_fused_swiglu = (
                            fused_swiglu_bf16 is not None
                            and x.dtype == torch.bfloat16
                            and fc1_out % 2 == 0
                        )
                        out = x if in_place else torch.empty((rows, w2_param.shape[0]), dtype=x.dtype, device=x.device)
                        for start in range(0, rows, chunk_rows):
                            stop = min(start + chunk_rows, rows)
                            x_chunk = x[start:stop]
                            if not x_chunk.is_contiguous():
                                x_chunk = x_chunk.contiguous()
                            h_chunk = F.linear(x_chunk, w1, b1)
                            del x_chunk
                            # Release h_chunk (2*ffn) immediately after SwiGLU before fc2
                            # allocates quantized input and output buffers.
                            if use_fused_swiglu and h_chunk.is_contiguous():
                                gate, up = h_chunk.chunk(2, dim=-1)
                                act_chunk = fused_swiglu_bf16(gate, up)
                                del gate, up, h_chunk
                            else:
                                act_chunk = ops._eager_input_act(h_chunk, "swiglu")
                                del h_chunk
                            y_chunk = F.linear(act_chunk, w2, b2)
                            del act_chunk
                            out[start:stop].copy_(y_chunk)
                            del y_chunk

                if not chunked_mlp_logged[0]:
                    chunked_mlp_logged[0] = True
                    log.info(
                        "[OmniXPU] H3 chunked MLP: rows=%d hidden=%d ffn=%d chunk_rows=%d in_place=%s fused_swiglu=%s",
                        rows,
                        x.shape[1],
                        fc1_out // 2,
                        chunk_rows,
                        in_place,
                        use_fused_swiglu,
                    )
                return out

            _run_chunked_mlp_ref[0] = _run_chunked_mlp

            @functools.wraps(orig_mlp_forward)
            def _chunked_mlp_forward(self, x):
                return _run_chunked_mlp(self, x, orig_mlp_forward)

            setattr(_chunked_mlp_forward, _CHUNKED_MLP_MARKER, True)
            mlp_cls.forward = _chunked_mlp_forward
            _patch_kj_chunked_mlp()
            log.info("[OmniXPU] MiniMax H3 token-chunked MLP hook applied (disable with OMNIXPU_H3_CHUNKED_MLP=0)")
    except Exception as exc:
        log.warning("[OmniXPU] MiniMax H3 token-chunked MLP hook skipped: %s", exc)

    return True, None
