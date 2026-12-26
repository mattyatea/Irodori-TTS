"""Fast fixed-condition W8A8+SmoothQuant CUDA inference engine for Irodori-TTS v5 RF models.

Targets single-voice / fixed-caption deployments on NVIDIA Turing+ GPUs (compute capability
>= 7.5, including GTX 1660 SUPER / RTX 20xx / 30xx / 40xx), where hardware INT8 matrix
multiplication (``torch._int_mm`` via DP4A / INT8 Tensor Cores) combined with NVRTC
``@torch.jit.script`` fusion requires no host C compiler (``gcc``) or Triton support.

Key optimizations (quality- and SilentCipher watermark-preserving):
- CPU-first FP32 load, optional LoRA merge, and precomputation of fixed voice/style caption
  projections, AdaLN timestep tables, and DurationPredictor modulations, pruning unused
  modules before GPU upload.
- Direct FP32 -> INT8 quantization of DiT projections with zero-runtime-cost clamped
  SmoothQuant (``s in [1.0, 4.0]`` absorbed into AdaLN, SwiGLU ``w3``, and fused
  attention-gate quantization).
- Batched tagged + untagged ModernBERT encoding with a lean direct forward path (FP32).
- Stacked single-GEMM text K/V projection across all DiT blocks into shared static buffers.
- Packed CFG branches for both ``alternating`` and ``independent`` guidance modes, with
  Layer-0 ``B=1`` sharing and shared-buffer CUDA Graphs across ``(B, S_bucket, T_bucket)``.
- CPU ``DurationTokenLayout`` construction + precomputed DurationPredictor modulations.
- Vectorized tail-trimming with an 8-frame right halo before FP32 DACVAE decoding.
- Fused GPU SilentCipher watermarking with direct single-hop GPU resampling when an output
  sample rate is specified.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import math
import secrets
import struct
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio

from .audio_io import find_flattening_points
from .codec import optimize_fp32_dacvae_decoder
from .duration_units import (
    BRACKET_CLOSE_FIRST,
    BRACKET_INSIDE_AFTER,
    BRACKET_OPEN,
    BRACKET_SELF_CLOSED,
    DurationTokenLayout,
)
from .guidance import CfgGuidance
from .inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, SamplingResult
from .lfm_decoder import LFMDecoder
from .lora import load_lora_adapter
from .request import DEFAULT_RF_STEPS, NONUNIFORM_RF_STEPS
from .rf import _time_schedule, temporal_score_rescale
from .text_normalization import normalize_text, tag_dropout_text

logger = logging.getLogger(__name__)

# Generic sentences used once at startup to identify persistent activation outlier channels
# for clamped SmoothQuant (s >= 1.0 never amplifies unseen channels).
_CALIBRATION_TEXTS = (
    "[gentle]こんにちは。よろしくお願いします。",
    "[cheerful, animated]わあ、すごい！楽しみだなあ！",
    "[calm, reflective]静かな夜に、ゆっくり考え事をしています。",
)

_S_BUCKETS = (32, 48, 64, 88, 128, 192, 256)
_T_BUCKETS = (32, 64)
_PRECAPTURE_S_BUCKETS = (32, 48, 64, 88, 128, 192)
_PRECAPTURE_T_BUCKET = 32
_MAX_GRAPH_S = _S_BUCKETS[-1]
_MAX_GRAPH_T = _T_BUCKETS[-1]
# 8 frames (320 ms) right halo matches full-length DACVAE decode to >96 dB (>16-bit exact).
_TRIM_DECODE_HALO_FRAMES = 8


def supports_fast_int8_rf(device: str | torch.device = "cuda") -> bool:
    """Return True when ``device`` is a CUDA GPU with compute capability >= 7.5 (INT8 DP4A)."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(dev)
    return (major, minor) >= (7, 5)


# ---------------------------------------------------------------------------
# NVRTC JIT-fused elementwise kernels (requires no host C compiler)
# ---------------------------------------------------------------------------
@torch.jit.script
def _jit_adaln_quant_i8(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    h = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    h = h * scale + shift
    h2d = h.reshape(-1, h.shape[-1])
    xs = h2d.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) * (1.0 / 127.0)
    xi8 = torch.round(h2d / xs).to(torch.int8)
    return xi8, xs


@torch.jit.script
def _jit_adaln_fp32(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float
) -> torch.Tensor:
    h = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return h * scale + shift


@torch.jit.script
def _jit_dequant_qkvg_rotary(
    qkvg_i32: torch.Tensor,
    xs: torch.Tensor,
    ws: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    B: int,
    S: int,
    H: int,
    Dh: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D = H * Dh
    half_h = H // 2
    qkvg = (qkvg_i32.to(torch.float32) * (xs * ws)).view(B, S, 4, D)
    q_raw = qkvg[:, :, 0, :].view(B, S, H, Dh)
    k_raw = qkvg[:, :, 1, :].view(B, S, H, Dh)
    v_out = qkvg[:, :, 2, :].view(B, S, H, Dh).transpose(1, 2)
    gate = qkvg[:, :, 3, :]

    qh = q_raw * torch.rsqrt((q_raw * q_raw).mean(dim=-1, keepdim=True) + eps) * q_norm_w
    qa = qh[:, :, :half_h, :]
    qb = qh[:, :, half_h:, :]
    qa0, qa1 = qa[..., 0::2], qa[..., 1::2]
    qrot = torch.stack((qa0 * cos - qa1 * sin, qa0 * sin + qa1 * cos), dim=-1).flatten(-2)
    q_out = torch.cat((qrot, qb), dim=2).transpose(1, 2)

    kh = k_raw * torch.rsqrt((k_raw * k_raw).mean(dim=-1, keepdim=True) + eps) * k_norm_w
    ka = kh[:, :, :half_h, :]
    kb = kh[:, :, half_h:, :]
    ka0, ka1 = ka[..., 0::2], ka[..., 1::2]
    krot = torch.stack((ka0 * cos - ka1 * sin, ka0 * sin + ka1 * cos), dim=-1).flatten(-2)
    k_out = torch.cat((krot, kb), dim=2).transpose(1, 2)
    return q_out, k_out, v_out, gate


@torch.jit.script
def _jit_rmsnorm_half_rotary(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> torch.Tensor:
    h = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * weight
    half_h = h.shape[2] // 2
    a = h[:, :, :half_h, :]
    b = h[:, :, half_h:, :]
    a0, a1 = a[..., 0::2], a[..., 1::2]
    rot = torch.stack((a0 * cos - a1 * sin, a0 * sin + a1 * cos), dim=-1).flatten(-2)
    return torch.cat((rot, b), dim=2)


@torch.jit.script
def _jit_sigmoid_smooth_quant_i8(
    y: torch.Tensor, gate: torch.Tensor, inv_smooth: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    h = (y * torch.sigmoid(gate) * inv_smooth).reshape(-1, y.shape[-1])
    xs = h.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) * (1.0 / 127.0)
    xi8 = torch.round(h / xs).to(torch.int8)
    return xi8, xs


@torch.jit.script
def _jit_dequant_swiglu_quant_i8(
    out_i32: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    h = out_i32.to(torch.float32) * (xs * ws)
    a, b = h.chunk(2, dim=-1)
    y = F.silu(a) * b
    ys = y.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) * (1.0 / 127.0)
    yi8 = torch.round(y / ys).to(torch.int8)
    return yi8, ys


@torch.jit.script
def _jit_dequant_gate_add(
    x: torch.Tensor,
    out_i32: torch.Tensor,
    xs: torch.Tensor,
    ws: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    o = (out_i32.to(torch.float32) * (xs * ws)).reshape_as(x)
    return x + gate * o


@torch.jit.script
def _jit_mb_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return q * cos + q_rot * sin, k * cos + k_rot * sin


@torch.jit.script
def _jit_mb_geglu(wi_out: torch.Tensor) -> torch.Tensor:
    x, gate = wi_out.chunk(2, dim=-1)
    return F.gelu(x) * gate


# ---------------------------------------------------------------------------
# Pure helper utilities
# ---------------------------------------------------------------------------
def _build_duration_layout_cpu(
    ids_list: list[int],
    bracket_codes_cpu: list[int],
    scope_open_map: dict[int, int],
    scope_close_map: dict[int, int],
    num_pairs: int,
    device: torch.device,
) -> DurationTokenLayout:
    """Exact CPU implementation of ``build_duration_token_layout`` for ``B=1``."""
    seq_len = len(ids_list)
    n_codes = len(bracket_codes_cpu)
    codes = [bracket_codes_cpu[tid] if 0 <= tid < n_codes else 0 for tid in ids_list]

    silent = [False] * seq_len
    unit = [-1] * seq_len

    next_b = [seq_len] * seq_len
    nxt = seq_len
    for i in range(seq_len - 1, -1, -1):
        next_b[i] = nxt
        if codes[i] != 0:
            nxt = i

    closed_at_open = [False] * seq_len
    for i in range(seq_len):
        code = codes[i]
        if code & BRACKET_OPEN:
            if code & BRACKET_INSIDE_AFTER:
                nb = next_b[i]
                closed_at_open[i] = (nb < seq_len) and bool(codes[nb] & BRACKET_CLOSE_FIRST)
            else:
                closed_at_open[i] = bool(code & BRACKET_SELF_CLOSED)

    inside_before = False
    last_open = -1
    unit_idx = -1
    for i in range(seq_len):
        code = codes[i]
        opens = bool(code & BRACKET_OPEN)
        if opens:
            last_open = i
        unit_closed = (last_open >= 0) and closed_at_open[last_open]
        member = (inside_before or opens) and unit_closed
        if member:
            silent[i] = True
            if opens:
                unit_idx += 1
            unit[i] = unit_idx
        if code != 0:
            inside_before = bool(code & BRACKET_INSIDE_AFTER)

    has_scope = any((tid in scope_open_map or tid in scope_close_map) for tid in ids_list)
    if not has_scope:
        scope_source = torch.full((seq_len, num_pairs), -1, dtype=torch.long, device=device)
    else:
        sources = [[-1] * num_pairs for _ in range(seq_len)]
        for k in range(num_pairs):
            depth = 0
            open_stack: dict[int, int] = {}
            for i, tid in enumerate(ids_list):
                if scope_open_map.get(tid) == k:
                    silent[i] = True
                    depth += 1
                    open_stack[depth] = i
                elif scope_close_map.get(tid) == k:
                    silent[i] = True
                    if depth > 0:
                        depth -= 1
                elif depth > 0:
                    sources[i][k] = open_stack[depth]
        scope_source = torch.tensor(sources, dtype=torch.long, device=device)

    return DurationTokenLayout(
        silent=torch.tensor(silent, dtype=torch.bool, device=device),
        unit=torch.tensor(unit, dtype=torch.long, device=device),
        scope_source=scope_source,
    )


def _quantize_weight_i8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 quantization returning ``(w_i8_t (K, N), w_scale (1, N))``."""
    w = weight.detach().float()
    w_scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    w_i8_t = (w / w_scale).round().clamp(-127, 127).to(torch.int8).t().contiguous()
    return w_i8_t, w_scale.t().contiguous()


def encode_pcm_or_wav(wav: torch.Tensor, fmt: str, sample_rate: int) -> bytes:
    """Validate finiteness, clamp & quantize mono audio to int16, and return PCM or WAV bytes."""
    if not bool(torch.isfinite(wav).all().item()):
        raise RuntimeError("Generated audio contains non-finite samples.")
    pcm_bytes = (
        (wav.detach().float().clamp(-1.0, 1.0).reshape(-1) * 32767.0)
        .to(torch.int16)
        .cpu()
        .numpy()
        .tobytes()
    )
    if fmt == "pcm":
        return pcm_bytes
    if fmt == "wav":
        n_bytes = len(pcm_bytes)
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + n_bytes,
            b"WAVE",
            b"fmt ",
            16,
            1,  # PCM
            1,  # mono
            int(sample_rate),
            int(sample_rate) * 2,
            2,  # block align
            16,  # bits per sample
            b"data",
            n_bytes,
        )
        return header + pcm_bytes
    raise ValueError(f"Unsupported format: {fmt!r}")


def _eval_cfg_step(
    step_idx: int,
    times: list[float],
    guidance: CfgGuidance,
    *,
    cfg_guidance_mode: str,
    has_tag: bool,
    has_voice: bool,
    has_style: bool,
    run_branches: Callable[[tuple[str, ...]], torch.Tensor],
) -> torch.Tensor:
    """Evaluate one RF Euler step with packed CFG branches for alternating or independent mode."""
    tv = times[step_idx]
    text_scale = float(guidance.scale_text) if guidance.scale_text > 0.0 else 0.0
    text_on = (text_scale > 0.0) and (guidance.min_t <= tv <= guidance.max_t)
    voice_on = (
        has_voice and (guidance.scale_voice > 0.0) and (guidance.min_t_voice <= tv <= guidance.max_t)
    )
    style_on = (
        has_style and (guidance.scale_style > 0.0) and (guidance.min_t_style <= tv <= guidance.max_t)
    )
    tag_coef = 0.0
    if has_tag:
        tag_t = guidance.scale_tag if (guidance.tag_start <= tv <= guidance.max_t) else 0.0
        text_t = text_scale if text_on else 0.0
        tag_coef = tag_t - text_t
    tag_on = has_tag and (tag_coef != 0.0)

    active: list[str] = []
    if text_on:
        active.append("text")
    if voice_on:
        active.append("voice")
    if style_on:
        active.append("style")
    if tag_on:
        active.append("tag")

    if not active:
        return run_branches(("cond",))[0:1]

    if cfg_guidance_mode == "independent":
        vs = run_branches(("cond", *active))
        full = v = vs[0:1]
        for bi, name in enumerate(active, start=1):
            scale = (
                tag_coef
                if name == "tag"
                else (
                    guidance.scale_text
                    if name == "text"
                    else (guidance.scale_voice if name == "voice" else guidance.scale_style)
                )
            )
            v = v + scale * (full - vs[bi : bi + 1])
        return v

    turns: list[str] = []
    if text_on or tag_on:
        turns.append("text")
    if voice_on:
        turns.append("voice")
    if style_on:
        turns.append("style")

    turn = turns[step_idx % len(turns)]
    if turn == "text":
        sub = tuple(n for n in ("text", "tag") if (text_on if n == "text" else tag_on))
        vs = run_branches(("cond", *sub))
        full = v = vs[0:1]
        for bi, name in enumerate(sub, start=1):
            scale = tag_coef if name == "tag" else guidance.scale_text
            v = v + scale * (full - vs[bi : bi + 1])
        return v

    vs = run_branches(("cond", turn))
    scale = guidance.scale_voice if turn == "voice" else guidance.scale_style
    return vs[0:1] + scale * (vs[0:1] - vs[1:2])


# ---------------------------------------------------------------------------
# FastInt8RFEngine
# ---------------------------------------------------------------------------
class FastInt8RFEngine:
    """Fixed-condition W8A8+SmoothQuant CUDA-Graphed inference engine for RF checkpoints."""

    def __init__(
        self,
        *,
        checkpoint_path: str,
        codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim",
        lora_adapter_path: str | Path | None = None,
        voice_caption: str | None = None,
        style_caption: str | None = None,
        default_request: SamplingRequest | None = None,
        model_device: str = "cuda",
        codec_device: str = "cuda",
        codec_deterministic_encode: bool = True,
        codec_deterministic_decode: bool = True,
        output_sample_rate: int | None = None,
        precapture_graphs: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.device = torch.device(model_device)
        if not supports_fast_int8_rf(self.device):
            raise RuntimeError(
                f"FastInt8RFEngine requires an NVIDIA CUDA GPU with compute capability >= 7.5, "
                f"got device={model_device!r}."
            )
        self.model_device = self.device
        self.codec_device = torch.device(codec_device)
        self.default_request = SamplingRequest(text="") if default_request is None else default_request
        self.lora_adapter_path = (
            None if lora_adapter_path is None else str(Path(lora_adapter_path).expanduser())
        )
        self.voice_caption = (
            None if voice_caption is None or not str(voice_caption).strip() else str(voice_caption).strip()
        )
        self.style_caption = (
            None if style_caption is None or not str(style_caption).strip() else str(style_caption).strip()
        )
        self.has_voice = self.voice_caption is not None
        self.has_style = self.style_caption is not None

        # 1. Load RF checkpoint on CPU in FP32 and codec on CUDA in FP32.
        runtime = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=str(checkpoint_path),
                model_device="cpu",
                codec_repo=str(codec_repo),
                model_precision="fp32",
                codec_device=str(codec_device),
                codec_precision="fp32",
                codec_deterministic_encode=bool(codec_deterministic_encode),
                codec_deterministic_decode=bool(codec_deterministic_decode),
            )
        )
        if runtime.is_meanflow:
            runtime.unload()
            raise RuntimeError("FastInt8RFEngine supports Rectified Flow (RF) checkpoints only.")

        self.runtime = runtime
        self.tokenizer = runtime.tokenizer
        self.defaults = runtime.defaults
        self.codec = runtime.codec
        self.hop_length = int(self.codec.decode_hop_length)
        self.codec_sample_rate = int(self.codec.decode_sample_rate)
        self.sample_rate = (
            self.codec_sample_rate if output_sample_rate is None else int(output_sample_rate)
        )
        self.output_sample_rate = self.sample_rate
        decoder_mod = getattr(self.codec.model, "decoder", None)
        self._trim_halo_frames = (
            max(_TRIM_DECODE_HALO_FRAMES, int(decoder_mod.receptive_field))
            if isinstance(decoder_mod, LFMDecoder)
            else _TRIM_DECODE_HALO_FRAMES
        )

        # Merge optional LoRA adapter in FP32 on CPU before pruning & INT8 quantization.
        model = runtime.model.eval()
        if self.lora_adapter_path is not None:
            peft_model = load_lora_adapter(
                model, Path(self.lora_adapter_path), is_trainable=False, torch_device="cpu"
            )
            model = peft_model.merge_and_unload(safe_merge=True).eval()
            del peft_model
            runtime.model = model

        self.num_layers = int(model.cfg.num_layers)
        self.num_heads = int(model.cfg.num_heads)
        self.model_dim = int(model.cfg.model_dim)
        self.head_dim = self.model_dim // self.num_heads
        self.latent_dim = int(model.cfg.latent_dim)
        self.norm_eps = float(model.cfg.norm_eps)

        # Resolve schedule parameters baked into precomputed AdaLN tables.
        self.t_schedule_mode = str(self.default_request.t_schedule_mode).strip().lower()
        self.sway_coeff = float(self.default_request.sway_coeff)
        if self.default_request.num_steps is not None:
            self.num_steps = int(self.default_request.num_steps)
        elif self.t_schedule_mode == "nonuniform":
            self.num_steps = NONUNIFORM_RF_STEPS
        else:
            self.num_steps = DEFAULT_RF_STEPS
        self.default_cfg_guidance_mode = (
            str(self.default_request.cfg_guidance_mode).strip().lower()
        )
        if self.default_cfg_guidance_mode not in {"alternating", "independent"}:
            raise ValueError(
                f"Unsupported cfg_guidance_mode={self.default_cfg_guidance_mode!r}; "
                "expected 'alternating' or 'independent'."
            )

        t_sched = _time_schedule(
            self.num_steps, self.t_schedule_mode, self.sway_coeff, torch.device("cpu")
        )
        self.times = t_sched[:-1].tolist()
        self.dt_schedule = (t_sched[1:] - t_sched[:-1]).tolist()

        # 2. Precompute fixed voice/style captions, AdaLN timestep tables, and DP modulations on CPU.
        with torch.inference_mode():
            caption_dim = int(model.cfg.caption_dim)
            if self.has_voice:
                voice_ids = runtime.caption_tokenizer.encode("Voice: " + self.voice_caption).unsqueeze(0)
                voice_mask = torch.ones_like(voice_ids, dtype=torch.bool)
                voice_state = model.caption_norm(
                    model._encode_tokens(
                        model.caption_encoder,
                        model.pretrained_caption_backbone,
                        voice_ids,
                        voice_mask,
                    )
                )
                v_cpu = voice_state.mean(dim=1)
            else:
                voice_state = None
                v_cpu = torch.zeros((1, caption_dim), dtype=torch.float32)

            if self.has_style:
                style_ids = runtime.caption_tokenizer.encode("Style: " + self.style_caption).unsqueeze(0)
                style_mask = torch.ones_like(style_ids, dtype=torch.bool)
                style_state = model.style_norm(
                    model._encode_tokens(
                        model.style_encoder,
                        model.pretrained_caption_backbone,
                        style_ids,
                        style_mask,
                    )
                )
                s_cpu = style_state.mean(dim=1)
            else:
                style_state = None
                s_cpu = torch.zeros((1, caption_dim), dtype=torch.float32)

            sp_state = torch.zeros((1, 2, int(model.cfg.speaker_dim)), dtype=torch.float32)
            sp_has = torch.zeros((1,), dtype=torch.bool)

            # Pre-project constant voice/style K/V across all DiT layers.
            hs = (self.num_heads, self.head_dim)
            self.voice_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
            self.style_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
            for block in model.blocks:
                attn = block.attention
                if voice_state is not None:
                    vk = (
                        attn.k_norm(attn.wk_voice(voice_state).unflatten(-1, hs))
                        .transpose(1, 2)
                        .to(self.device)
                        .contiguous()
                    )
                    vv = (
                        attn.wv_voice(voice_state)
                        .unflatten(-1, hs)
                        .transpose(1, 2)
                        .to(self.device)
                        .contiguous()
                    )
                    self.voice_kv.append((vk, vv))
                if style_state is not None:
                    stk = (
                        attn.k_norm(attn.wk_style(style_state).unflatten(-1, hs))
                        .transpose(1, 2)
                        .to(self.device)
                        .contiguous()
                    )
                    stv = (
                        attn.wv_style(style_state)
                        .unflatten(-1, hs)
                        .transpose(1, 2)
                        .to(self.device)
                        .contiguous()
                    )
                    self.style_kv.append((stk, stv))
            self.voice_len = int(self.voice_kv[0][0].shape[2]) if self.voice_kv else 0
            self.style_len = int(self.style_kv[0][0].shape[2]) if self.style_kv else 0
            self.fixed_ctx_len = self.voice_len + self.style_len

            # Precompute step AdaLN parameters for every step and layer.
            raw_step_adaln: list[list[tuple[torch.Tensor, ...]]] = []
            for tv in self.times:
                ce = model._timestep_condition(torch.tensor([tv]), None, torch.float32)
                layer_params = []
                for block in model.blocks:
                    parts = []
                    for adaln in (block.attention_adaln, block.mlp_adaln):
                        sh, sc, gt = ce.chunk(3, dim=-1)
                        sh = (adaln.shift_up(adaln.shift_down(F.silu(sh))) + sh).to(self.device)
                        sc = (1.0 + (adaln.scale_up(adaln.scale_down(F.silu(sc))) + sc)).to(
                            self.device
                        )
                        gt = torch.tanh(adaln.gate_up(adaln.gate_down(F.silu(gt))) + gt).to(
                            self.device
                        )
                        parts.extend((sh.contiguous(), sc.contiguous(), gt.contiguous()))
                    layer_params.append(tuple(parts))
                raw_step_adaln.append(layer_params)

            # Precompute constant DurationPredictor modulations & CPU layout tables.
            dp = model.duration_predictor
            if dp is not None:
                sp_vec = dp._speaker_vec(
                    batch_size=1,
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                    speaker_state=sp_state,
                    has_speaker=sp_has,
                )
                self.dp_mod = []
                for blk in dp.token_blocks:
                    mod = (
                        blk.modulation(F.silu(sp_vec))
                        + blk.voice_modulation(F.silu(v_cpu))
                        + blk.style_modulation(F.silu(s_cpu))
                    )
                    sh, sc, gt = (p.unsqueeze(1) for p in mod.chunk(3, dim=-1))
                    self.dp_mod.append(
                        (
                            sh.to(self.device).contiguous(),
                            (1.0 + sc).to(self.device).contiguous(),
                            torch.tanh(gt).to(self.device).contiguous(),
                        )
                    )
                self._bracket_codes_cpu = dp.bracket_codes.detach().cpu().tolist()
                self._scope_open_map = {
                    int(v): i for i, v in enumerate(dp.scope_open_ids.detach().cpu().tolist())
                }
                self._scope_close_map = {
                    int(v): i for i, v in enumerate(dp.scope_close_ids.detach().cpu().tolist())
                }
                self._num_scope_pairs = len(self._scope_open_map)
            else:
                self.dp_mod = []
                self._bracket_codes_cpu = []
                self._scope_open_map = {}
                self._scope_close_map = {}
                self._num_scope_pairs = 0

        # 3. Prune unused modules on CPU before uploading active weights to GPU.
        for attr in (
            "pretrained_caption_backbone",
            "caption_encoder",
            "caption_norm",
            "style_encoder",
            "style_norm",
            "speaker_encoder",
            "speaker_norm",
            "prefix_encoder",
            "prefix_norm",
            "cond_module",
        ):
            if hasattr(model, attr):
                setattr(model, attr, None)
        for block in model.blocks:
            for attr in (
                "wk_speaker",
                "wv_speaker",
                "wk_voice",
                "wv_voice",
                "wk_style",
                "wv_style",
                "wk_latent",
                "wv_latent",
            ):
                if hasattr(block.attention, attr):
                    setattr(block.attention, attr, None)
            block.attention_adaln = None
            block.mlp_adaln = None

        # Optimize FP32 DACVAE decoder (and drop unused encoder) + drop duplicate SilentCipher weights.
        optimize_fp32_dacvae_decoder(self.codec.model, prune_encoder=True)
        runtime.watermarker.drop_backend_model()
        self.watermarker = runtime.watermarker
        self._fallback_resampler = (
            torchaudio.transforms.Resample(self.codec_sample_rate, self.sample_rate).to(self.device)
            if (not self.watermarker.ready and self.codec_sample_rate != self.sample_rate)
            else None
        )

        # 4. Move active modules to CUDA in FP32.
        self.text_backbone = model.pretrained_text_backbone.to(self.device).eval()
        self.text_encoder = model.text_encoder.to(self.device).eval()
        self.text_norm = model.text_norm.to(self.device).eval()
        self.duration_predictor = (
            None if model.duration_predictor is None else model.duration_predictor.to(self.device).eval()
        )
        self.in_proj = model.in_proj.to(self.device).eval()
        self.out_norm = model.out_norm.to(self.device).eval()
        self.out_proj = model.out_proj.to(self.device).eval()

        # Precompute ModernBERT rotary tables for lean direct forward when supported.
        mb = getattr(self.text_backbone, "backbone", None)
        self._mb = None
        self._mb_rope: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if mb is not None and hasattr(mb, "rotary_emb") and hasattr(mb, "layers"):
            mb_cfg = mb.config
            self._mb = mb
            self._mb_sliding_window = int(getattr(mb_cfg, "sliding_window", 0) or 0)
            self._mb_heads = int(mb_cfg.num_attention_heads)
            self._mb_hidden = int(mb_cfg.hidden_size)
            self._mb_head_dim = self._mb_hidden // self._mb_heads
            max_text_len = max(1024, int(self.defaults.max_text_len))
            pos_ids = torch.arange(max_text_len, device=self.device).unsqueeze(0)
            dummy_mb = torch.empty((1, max_text_len, self._mb_hidden), device=self.device)
            with torch.inference_mode():
                for lt in set(mb_cfg.layer_types):
                    c, s = mb.rotary_emb(dummy_mb, pos_ids, lt)
                    self._mb_rope[lt] = (c.unsqueeze(1).contiguous(), s.unsqueeze(1).contiguous())

        # Precompute DiT RoPE cos/sin table.
        max_frames = max(int(self.defaults.max_clip_frames), _MAX_GRAPH_S) + 16
        inv = 10000.0 ** (
            -torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32)
            / self.head_dim
        )
        pos = torch.arange(max_frames, device=self.device, dtype=torch.float32)
        angle = pos[:, None] * inv[None, :]
        self.rope_cos = angle.cos()[None, :, None, :].contiguous()
        self.rope_sin = angle.sin()[None, :, None, :].contiguous()

        # Extract fused FP32 DiT weights + stacked multi-layer text KV projector.
        fp32_blocks = []
        w_kv_text_list = []
        k_norm_list = []
        for block in model.blocks:
            attn, mlp = block.attention, block.mlp
            w_kv_text = (
                torch.cat([attn.wk_text.weight, attn.wv_text.weight], dim=0)
                .detach()
                .float()
                .to(self.device)
            )
            k_norm_w = attn.k_norm.weight.detach().float().to(self.device).contiguous()
            w_kv_text_list.append(w_kv_text)
            k_norm_list.append(k_norm_w)
            fp32_blocks.append(
                {
                    "w_qkvg": torch.cat(
                        [attn.wq.weight, attn.wk.weight, attn.wv.weight, attn.gate.weight], dim=0
                    )
                    .detach()
                    .float()
                    .to(self.device),
                    "w_o": attn.wo.weight.detach().float().to(self.device),
                    "w_13": torch.cat([mlp.w1.weight, mlp.w3.weight], dim=0)
                    .detach()
                    .float()
                    .to(self.device),
                    "w_2": mlp.w2.weight.detach().float().to(self.device),
                    "q_norm_w": attn.q_norm.weight.detach().float().to(self.device).contiguous(),
                    "k_norm_w": k_norm_w,
                }
            )
        model.blocks = None
        gc.collect()

        self.w_kv_text_all = torch.cat(w_kv_text_list, dim=0).contiguous()  # (L * 2 * D, text_dim)
        self.k_norm_all = torch.stack(k_norm_list, dim=0).unsqueeze(1).contiguous()  # (L, 1, H, Dh)

        # 5. Calibrate clamped SmoothQuant (s in [1.0, 4.0]) on 3 generic sentences in FP32.
        act_max = self._calibrate_smoothquant(fp32_blocks, raw_step_adaln)

        # 6. Absorb SmoothQuant with zero runtime overhead & quantize DiT weights FP32 -> INT8.
        self.dit_blocks = []
        sq_step_adaln = [[list(lp) for lp in sl] for sl in raw_step_adaln]
        for li, bd in enumerate(fp32_blocks):
            w_qkvg = bd["w_qkvg"]
            w_o = bd["w_o"]
            w_13 = bd["w_13"]
            w_2 = bd["w_2"]

            scales = {}
            for pname in ("qkvg", "wo", "w13", "w2"):
                xm = act_max[(li, pname)].clamp_min(1e-5)
                med = xm.median().clamp_min(1e-5)
                scales[pname] = (xm / med).pow(0.5).clamp(1.0, 4.0)

            s_qkvg = scales["qkvg"]
            s_wo = scales["wo"]
            s_w13 = scales["w13"]
            s_w2 = scales["w2"]

            inv_sq = (1.0 / s_qkvg).view(1, 1, -1)
            inv_sw13 = (1.0 / s_w13).view(1, 1, -1)
            for si in range(self.num_steps):
                a_sh, a_sc, a_gt, m_sh, m_sc, m_gt = sq_step_adaln[si][li]
                sq_step_adaln[si][li] = (
                    a_sh * inv_sq,
                    a_sc * inv_sq,
                    a_gt,
                    m_sh * inv_sw13,
                    m_sc * inv_sw13,
                    m_gt,
                )

            w_qkvg = w_qkvg * s_qkvg.view(1, -1)
            w_o = w_o * s_wo.view(1, -1)
            w_13 = w_13 * s_w13.view(1, -1)
            hidden = w_13.shape[0] // 2
            w_13[hidden:] = w_13[hidden:] * (1.0 / s_w2).view(-1, 1)
            w_2 = w_2 * s_w2.view(1, -1)

            self.dit_blocks.append(
                {
                    "qkvg": _quantize_weight_i8(w_qkvg),
                    "wo": _quantize_weight_i8(w_o),
                    "wo_inv_s": (1.0 / s_wo).view(1, 1, -1).contiguous(),
                    "w13": _quantize_weight_i8(w_13),
                    "w2": _quantize_weight_i8(w_2),
                    "q_norm_w": bd["q_norm_w"],
                    "k_norm_w": bd["k_norm_w"],
                }
            )
            bd.clear()

        del fp32_blocks, raw_step_adaln, act_max
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        torch.cuda.empty_cache()

        self.step_adaln = torch.stack(
            [
                torch.stack([torch.stack(lp, dim=0) for lp in sl], dim=0)
                for sl in sq_step_adaln
            ],
            dim=0,
        ).contiguous()  # (num_steps, num_layers, 6, 1, 1, D)

        # 7. Allocate one shared zero-concatenation static buffer set for all CUDA Graphs.
        # Key axis layout: [0:V] voice | [V:V+ST] style | [V+ST:V+ST+T_pad] text | [...:+S_pad] self
        # Max packed branches: cond + text + tag + optional voice + optional style.
        self._max_b = 3 + int(self.has_voice) + int(self.has_style)
        kv_max = self.fixed_ctx_len + _MAX_GRAPH_T + _MAX_GRAPH_S
        self._sh_x = torch.zeros((1, _MAX_GRAPH_S, self.latent_dim), device=self.device)
        self._sh_ad = torch.zeros((self.num_layers, 6, 1, 1, self.model_dim), device=self.device)
        self._sh_K = torch.zeros(
            (self.num_layers, self._max_b, self.num_heads, kv_max, self.head_dim),
            device=self.device,
        )
        self._sh_V = torch.zeros(
            (self.num_layers, self._max_b, self.num_heads, kv_max, self.head_dim),
            device=self.device,
        )
        if self.has_voice:
            for li, (vk, vv) in enumerate(self.voice_kv):
                self._sh_K[li, :, :, : self.voice_len, :].copy_(vk.expand(self._max_b, -1, -1, -1))
                self._sh_V[li, :, :, : self.voice_len, :].copy_(vv.expand(self._max_b, -1, -1, -1))
        if self.has_style:
            v_end = self.voice_len
            st_end = self.fixed_ctx_len
            for li, (stk, stv) in enumerate(self.style_kv):
                self._sh_K[li, :, :, v_end:st_end, :].copy_(stk.expand(self._max_b, -1, -1, -1))
                self._sh_V[li, :, :, v_end:st_end, :].copy_(stv.expand(self._max_b, -1, -1, -1))
        self._sh_mask = torch.ones((self._max_b, 1, 1, kv_max), device=self.device, dtype=torch.bool)

        self._graph_pool = torch.cuda.graph_pool_handle()
        self._graph_stream = torch.cuda.Stream(device=self.device)
        self._graphs: dict[tuple[int, int, int], dict] = {}
        self._step_events = [torch.cuda.Event() for _ in range(2)]
        self._stage_event = torch.cuda.Event()

        if precapture_graphs:
            default_bsz = (1, 2, 3) if self.default_cfg_guidance_mode == "alternating" else tuple(
                range(1, self._max_b + 1)
            )
            for s_pad in _PRECAPTURE_S_BUCKETS:
                for bsz in default_bsz:
                    self._get_graph(bsz, s_pad, _PRECAPTURE_T_BUCKET)
            torch.cuda.synchronize(self.device)

        logger.info(
            "FastInt8RFEngine ready in %.2fs (mode=%s, voice=%s, style=%s, lora=%s, "
            "VRAM alloc=%.1f MiB, reserved=%.1f MiB, graphs=%d)",
            time.perf_counter() - t0,
            self.default_cfg_guidance_mode,
            self.has_voice,
            self.has_style,
            self.lora_adapter_path is not None,
            torch.cuda.memory_allocated(self.device) / 1048576.0,
            torch.cuda.memory_reserved(self.device) / 1048576.0,
            len(self._graphs),
        )

    def can_handle_request(self, req: SamplingRequest) -> bool:
        """Return True when ``req`` is compatible with this engine's precomputed fixed state."""
        if req.speaker_kind != "none":
            return False
        if req.continuation_wav or req.continuation_latent or req.original_text:
            return False
        if int(req.num_candidates) != 1:
            return False
        mode = str(req.cfg_guidance_mode).strip().lower()
        if mode not in {"alternating", "independent"}:
            return False
        if req.num_steps is not None and int(req.num_steps) != self.num_steps:
            return False
        if str(req.t_schedule_mode).strip().lower() != self.t_schedule_mode:
            return False
        if float(req.sway_coeff) != self.sway_coeff:
            return False
        if req.speaker_kv_scale is not None:
            return False
        req_voice = None if req.voice_caption is None else str(req.voice_caption).strip()
        if req_voice and req_voice != self.voice_caption:
            return False
        req_style = None if req.style_caption is None else str(req.style_caption).strip()
        if req_style and req_style != self.style_caption:
            return False
        req_lora = req.lora_adapter_dir
        if req_lora is not None:
            resolved_req = str(Path(req_lora).expanduser())
            if self.lora_adapter_path is None or resolved_req != self.lora_adapter_path:
                return False
        return True

    def unload(self) -> None:
        """Release CUDA graphs and GPU buffers."""
        self._graphs.clear()
        self.dit_blocks.clear()
        self.voice_kv.clear()
        self.style_kv.clear()
        gc.collect()
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------ calibration
    @torch.inference_mode()
    def _calibrate_smoothquant(self, fp32_blocks: list[dict], raw_step_adaln: list) -> dict:
        act_max: dict[tuple[int, str], torch.Tensor] = {}

        def _record(key: tuple[int, str], x: torch.Tensor) -> None:
            cm = x.detach().reshape(-1, x.shape[-1]).abs().amax(dim=0)
            prev = act_max.get(key)
            act_max[key] = cm if prev is None else torch.maximum(prev, cm)

        H, Dh, D, eps = self.num_heads, self.head_dim, self.model_dim, self.norm_eps
        guidance = self.default_request.guidance()

        def _fp32_step(
            x_in: torch.Tensor,
            si: int,
            branches: tuple[str, ...],
            *,
            s_frames: int,
            cos: torch.Tensor,
            sin: torch.Tensor,
            k_all: torch.Tensor,
            v_all: torch.Tensor,
            lf: int,
            has_untagged: bool,
        ) -> torch.Tensor:
            bsz = len(branches)
            x = self.in_proj(x_in).expand(bsz, s_frames, D).contiguous()
            for li, bd in enumerate(fp32_blocks):
                a_sh, a_sc, a_gt, m_sh, m_sc, m_gt = raw_step_adaln[si][li]
                h = _jit_adaln_fp32(x, a_sh, a_sc, eps)
                _record((li, "qkvg"), h)
                q_raw, k_raw, v_raw, gate_raw = (
                    F.linear(h, bd["w_qkvg"]).view(bsz, s_frames, 4, D).unbind(dim=2)
                )
                q_r = _jit_rmsnorm_half_rotary(
                    q_raw.view(bsz, s_frames, H, Dh), bd["q_norm_w"], cos, sin, eps
                ).transpose(1, 2)
                k_r = _jit_rmsnorm_half_rotary(
                    k_raw.view(bsz, s_frames, H, Dh), bd["k_norm_w"], cos, sin, eps
                ).transpose(1, 2)
                v_r = v_raw.view(bsz, s_frames, H, Dh).transpose(1, 2)
                tk, tv = k_all[li : li + 1, :, :lf, :], v_all[li : li + 1, :, :lf, :]
                uk = k_all[li : li + 1, :, lf:, :] if has_untagged else None
                uv = v_all[li : li + 1, :, lf:, :] if has_untagged else None
                vk_pair = self.voice_kv[li] if self.has_voice else None
                stk_pair = self.style_kv[li] if self.has_style else None
                outs = []
                for bi, bm in enumerate(branches):
                    qi, ki, vi = q_r[bi : bi + 1], k_r[bi : bi + 1], v_r[bi : bi + 1]
                    ks = [ki]
                    vs = [vi]
                    if bm == "tag" and uk is not None and uv is not None:
                        ks.append(uk)
                        vs.append(uv)
                    elif bm != "text":
                        ks.append(tk)
                        vs.append(tv)
                    if vk_pair is not None and bm != "voice":
                        ks.append(vk_pair[0])
                        vs.append(vk_pair[1])
                    if stk_pair is not None and bm != "style":
                        ks.append(stk_pair[0])
                        vs.append(stk_pair[1])
                    outs.append(
                        F.scaled_dot_product_attention(qi, torch.cat(ks, 2), torch.cat(vs, 2))
                    )
                y = torch.cat(outs, 0).transpose(1, 2).reshape(bsz, s_frames, D) * torch.sigmoid(
                    gate_raw
                )
                _record((li, "wo"), y)
                x = x + a_gt * F.linear(y, bd["w_o"])

                hm = _jit_adaln_fp32(x, m_sh, m_sc, eps)
                _record((li, "w13"), hm)
                a_p, b_p = F.linear(hm, bd["w_13"]).chunk(2, dim=-1)
                sw = F.silu(a_p) * b_p
                _record((li, "w2"), sw)
                x = x + m_gt * F.linear(sw, bd["w_2"])
            return self.out_proj(self.out_norm(x))

        for text in _CALIBRATION_TEXTS:
            norm_t = normalize_text(text, preserve_tags=True).strip()
            un_t = tag_dropout_text(norm_t)
            t_state, u_state, ids_f_list = self._encode_texts(norm_t, un_t, guidance)
            if self.duration_predictor is not None:
                s_frames, _ = self._predict_frames(t_state, ids_f_list, self.default_request)
            else:
                s_frames = 50
            lf = int(t_state.shape[1])
            h_cat = torch.cat([t_state, u_state], dim=1) if u_state is not None else t_state
            k_all, v_all = self._project_text_kv_tensors(h_cat)

            rng = torch.Generator(device=self.device).manual_seed(123)
            x_t = torch.randn(
                (1, s_frames, self.latent_dim),
                device=self.device,
                dtype=torch.float32,
                generator=rng,
            )
            cos, sin = self.rope_cos[:, :s_frames], self.rope_sin[:, :s_frames]
            has_untagged = u_state is not None
            has_tag = has_untagged and guidance.needs_tag_branch
            for si in range(self.num_steps):
                v = _eval_cfg_step(
                    si,
                    self.times,
                    guidance,
                    cfg_guidance_mode="alternating",
                    has_tag=has_tag,
                    has_voice=self.has_voice,
                    has_style=self.has_style,
                    run_branches=lambda branches, _x=x_t, _si=si, _sf=s_frames, _c=cos, _s=sin, _ka=k_all, _va=v_all, _lf=lf, _hu=has_untagged: _fp32_step(
                        _x,
                        _si,
                        branches,
                        s_frames=_sf,
                        cos=_c,
                        sin=_s,
                        k_all=_ka,
                        v_all=_va,
                        lf=_lf,
                        has_untagged=_hu,
                    ),
                )
                x_t = x_t + v * self.dt_schedule[si]
        return act_max

    # ------------------------------------------------------------------ encoders
    @torch.inference_mode()
    def _lean_modernbert(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if self._mb is None or seq_len > self._mb_sliding_window + 1:
            return self.text_backbone(input_ids, mask)
        mb = self._mb
        h = mb.embeddings.norm(mb.embeddings.tok_embeddings(input_ids))
        am = None if (bsz == 1 and bool(mask.all().item())) else mask[:, None, None, :]
        c_full, s_full = self._mb_rope["full_attention"]
        c_full, s_full = c_full[:, :, :seq_len, :], s_full[:, :, :seq_len, :]
        c_slide, s_slide = self._mb_rope["sliding_attention"]
        c_slide, s_slide = c_slide[:, :, :seq_len, :], s_slide[:, :, :seq_len, :]
        nh, hd, hidden = self._mb_heads, self._mb_head_dim, self._mb_hidden

        for layer in mb.layers:
            ln_h = layer.attn_norm(h)
            q, k, v = layer.attn.Wqkv(ln_h).view(bsz, seq_len, 3, nh, hd).unbind(dim=2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            if layer.attention_type == "full_attention":
                q, k = _jit_mb_rope(q, k, c_full, s_full)
            else:
                q, k = _jit_mb_rope(q, k, c_slide, s_slide)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
            h = h + layer.attn.Wo(y.transpose(1, 2).reshape(bsz, seq_len, hidden))
            h = h + layer.mlp.Wo(_jit_mb_geglu(layer.mlp.Wi(layer.mlp_norm(h))))

        h = mb.final_norm(h)
        return h * mask.unsqueeze(-1).to(h.dtype)

    @torch.inference_mode()
    def _encode_texts(
        self,
        norm_text: str,
        untagged_text: str | None,
        guidance: CfgGuidance,
        *,
        max_text_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[int]]:
        max_len = int(max_text_len or self.default_request.max_text_len or self.defaults.max_text_len)
        ids_full = self.tokenizer.encode(norm_text)
        lf = int(ids_full.numel())
        if lf == 0 or lf > max_len:
            raise ValueError(f"text: {lf} tokens outside [1,{max_len}]")
        ids_full_list = ids_full.tolist()

        if untagged_text is None or not guidance.needs_tag_branch:
            ids = ids_full.unsqueeze(0).to(self.device)
            mask = torch.ones((1, lf), dtype=torch.bool, device=self.device)
            state = self._lean_modernbert(ids, mask)
            h = self.text_norm(self._project_text_state(state, mask))
            return h, None, ids_full_list

        ids_un = self.tokenizer.encode(untagged_text)
        lu = int(ids_un.numel())
        if lu == 0 or lu > max_len:
            raise ValueError(f"untagged text: {lu} tokens outside [1,{max_len}]")
        ml = max(lf, lu)
        ids_batch = torch.full(
            (2, ml), self.tokenizer.pad_token_id, dtype=torch.long, device=self.device
        )
        mask_batch = torch.zeros((2, ml), dtype=torch.bool, device=self.device)
        ids_batch[0, :lf].copy_(ids_full.to(self.device))
        mask_batch[0, :lf] = True
        ids_batch[1, :lu].copy_(ids_un.to(self.device))
        mask_batch[1, :lu] = True
        state = self._lean_modernbert(ids_batch, mask_batch)
        h = self.text_norm(self._project_text_state(state, mask_batch))
        return h[0:1, :lf], h[1:2, :lu], ids_full_list

    def _project_text_state(self, state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        proj = self.text_encoder
        projected = proj.projector(state)
        residual = F.silu(proj.residual_up(proj.residual_norm(state)))
        projected = projected + proj.residual_down(residual)
        return projected * mask.unsqueeze(-1).to(projected.dtype)

    @torch.inference_mode()
    def _predict_frames(
        self, text_state: torch.Tensor, ids_list: list[int], req: SamplingRequest
    ) -> tuple[int, int]:
        clip_frames = int(self.defaults.max_clip_frames)
        clip_seconds = clip_frames * self.hop_length / float(self.codec_sample_rate)
        min_seconds = float(req.min_seconds)
        max_seconds = (
            clip_seconds if req.max_seconds is None else min(float(req.max_seconds), clip_seconds)
        )
        max_samples = (
            math.floor(max_seconds * self.codec_sample_rate) if math.isfinite(max_seconds) else None
        )
        if max_samples is not None and max_samples < 1:
            raise ValueError("max_seconds must allow at least one audio sample")
        if req.seconds is not None:
            clamped = min(max_seconds, max(min_seconds, float(req.seconds)))
            target_samples = max(1, int(clamped * self.codec_sample_rate))
            target_frames = math.ceil(target_samples / self.hop_length)
            return target_frames, target_samples

        dp = self.duration_predictor
        if dp is None:
            raise RuntimeError("Duration predictor is unavailable; set explicit seconds.")
        h = dp.token_input_proj(text_state)
        for blk, (sh, sc, gt) in zip(dp.token_blocks, self.dp_mod, strict=True):
            h = h + gt * blk.mlp(blk.norm(h) * sc + sh)
        layout = _build_duration_layout_cpu(
            ids_list,
            self._bracket_codes_cpu,
            self._scope_open_map,
            self._scope_close_map,
            self._num_scope_pairs,
            self.device,
        )
        rows = torch.zeros(len(ids_list), dtype=torch.long, device=self.device)
        total, _ = dp.sum_token_frames(h[0], rows, 1, layout)
        predicted_frames = float(total.clamp_min(0.0).mean().item())
        min_frames = max(1, math.ceil(min_seconds * self.codec_sample_rate / self.hop_length))
        max_frames = clip_frames if max_samples is None else max(1, max_samples // self.hop_length)
        target_frames = int(round(predicted_frames * float(req.duration_scale)))
        target_frames = max(min_frames, min(max_frames, target_frames))
        target_samples = int(target_frames * self.hop_length)
        if max_samples is not None:
            target_samples = min(target_samples, max_samples)
        return target_frames, target_samples

    @torch.inference_mode()
    def predict_seconds(
        self, req: SamplingRequest, *, log_fn: Callable[[str], None] | None = None
    ) -> float:
        """Predict generated duration in seconds without running diffusion or decoding."""
        del log_fn
        norm_text = normalize_text(str(req.text), preserve_tags=True).strip()
        if not norm_text:
            raise ValueError("text became empty after normalization.")
        t_state, _, ids_f_list = self._encode_texts(
            norm_text, None, req.guidance(), max_text_len=req.max_text_len
        )
        _, target_samples = self._predict_frames(t_state, ids_f_list, req)
        return float(target_samples) / float(self.codec_sample_rate)

    @torch.inference_mode()
    def _project_text_kv_tensors(self, h_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single stacked GEMM projecting text states for all DiT blocks."""
        seq_cat = int(h_cat.shape[1])
        kv = F.linear(h_cat[0], self.w_kv_text_all).view(
            seq_cat, self.num_layers, 2, self.num_heads, self.head_dim
        )
        k = kv[:, :, 0].transpose(0, 1)  # (L, seq_cat, H, Dh)
        v = kv[:, :, 1].permute(1, 2, 0, 3)  # (L, H, seq_cat, Dh)
        k = (
            k * torch.rsqrt((k * k).mean(dim=-1, keepdim=True) + self.norm_eps) * self.k_norm_all
        ).transpose(1, 2)
        return k, v

    # ------------------------------------------------------------------ CUDA graphs
    def _get_graph(self, bsz: int, s_pad: int, t_pad: int) -> dict:
        key = (bsz, s_pad, t_pad)
        cached = self._graphs.get(key)
        if cached is not None:
            return cached

        H, Dh, D, eps = self.num_heads, self.head_dim, self.model_dim, self.norm_eps
        c_len = self.fixed_ctx_len
        s_off = c_len + t_pad
        kv_len = s_off + s_pad

        x_in = self._sh_x[:, :s_pad, :]
        k_slice = self._sh_K[:, :bsz, :, :kv_len, :]
        v_slice = self._sh_V[:, :bsz, :, :kv_len, :]
        mask_in = self._sh_mask[:bsz, :, :, :kv_len]
        cos = self.rope_cos[:, :s_pad]
        sin = self.rope_sin[:, :s_pad]

        def _body() -> torch.Tensor:
            x0 = self.in_proj(x_in)
            for i, block in enumerate(self.dit_blocks):
                a_sh, a_sc, a_gt, m_sh, m_sc, m_gt = (
                    self._sh_ad[i, 0],
                    self._sh_ad[i, 1],
                    self._sh_ad[i, 2],
                    self._sh_ad[i, 3],
                    self._sh_ad[i, 4],
                    self._sh_ad[i, 5],
                )
                if i == 0 and bsz > 1:
                    # Layer 0 shares identical input across all CFG branches: run qkvg at B=1.
                    xi8, xs = _jit_adaln_quant_i8(x0, a_sh, a_sc, eps)
                    qkvg_i32 = torch._int_mm(xi8, block["qkvg"][0])
                    q_r, k_r, v_r, gate_raw = _jit_dequant_qkvg_rotary(
                        qkvg_i32,
                        xs,
                        block["qkvg"][1],
                        block["q_norm_w"],
                        block["k_norm_w"],
                        cos,
                        sin,
                        1,
                        s_pad,
                        H,
                        Dh,
                        eps,
                    )
                    q_r = q_r.expand(bsz, -1, -1, -1)
                    k_slice[i, :, :, s_off:, :].copy_(k_r.expand(bsz, -1, -1, -1))
                    v_slice[i, :, :, s_off:, :].copy_(v_r.expand(bsz, -1, -1, -1))
                    gate_raw = gate_raw.expand(bsz, -1, -1)
                    x = x0.expand(bsz, -1, -1)
                else:
                    if i == 0:
                        x = x0
                    xi8, xs = _jit_adaln_quant_i8(x, a_sh, a_sc, eps)
                    qkvg_i32 = torch._int_mm(xi8, block["qkvg"][0])
                    q_r, k_r, v_r, gate_raw = _jit_dequant_qkvg_rotary(
                        qkvg_i32,
                        xs,
                        block["qkvg"][1],
                        block["q_norm_w"],
                        block["k_norm_w"],
                        cos,
                        sin,
                        bsz,
                        s_pad,
                        H,
                        Dh,
                        eps,
                    )
                    k_slice[i, :, :, s_off:, :].copy_(k_r)
                    v_slice[i, :, :, s_off:, :].copy_(v_r)

                y = F.scaled_dot_product_attention(q_r, k_slice[i], v_slice[i], attn_mask=mask_in)
                y = y.transpose(1, 2).reshape(bsz, s_pad, D)
                yi8, ys = _jit_sigmoid_smooth_quant_i8(y, gate_raw, block["wo_inv_s"])
                o_i32 = torch._int_mm(yi8, block["wo"][0])
                x = _jit_dequant_gate_add(x, o_i32, ys, block["wo"][1], a_gt)

                mi8, ms = _jit_adaln_quant_i8(x, m_sh, m_sc, eps)
                o13_i32 = torch._int_mm(mi8, block["w13"][0])
                hi8, hs = _jit_dequant_swiglu_quant_i8(o13_i32, ms, block["w13"][1])
                o2_i32 = torch._int_mm(hi8, block["w2"][0])
                x = _jit_dequant_gate_add(x, o2_i32, hs, block["w2"][1], m_gt)
            return self.out_proj(self.out_norm(x))

        curr = torch.cuda.current_stream(self.device)
        self._graph_stream.wait_stream(curr)
        with torch.cuda.stream(self._graph_stream), torch.inference_mode():
            for _ in range(3):
                _ = _body()
        curr.wait_stream(self._graph_stream)

        graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(graph, pool=self._graph_pool, stream=self._graph_stream),
            torch.inference_mode(),
        ):
            out = _body()

        entry = {
            "graph": graph,
            "out": out,
            "keep": (x_in, k_slice, v_slice, mask_in, cos, sin),
        }
        self._graphs[key] = entry
        return entry

    @torch.inference_mode()
    def _dit_eager_w8a8(
        self,
        x_t: torch.Tensor,
        step_idx: int,
        branches: tuple[str, ...],
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        lf: int,
    ) -> torch.Tensor:
        """Fallback eager W8A8 DiT forward for lengths exceeding the graph bucket range."""
        bsz = len(branches)
        s_frames = int(x_t.shape[1])
        H, Dh, D, eps = self.num_heads, self.head_dim, self.model_dim, self.norm_eps
        # torch._int_mm requires M > 16 and M % 8 == 0.
        s_pad = max(24, ((s_frames + 7) // 8) * 8)
        pad_s = s_pad - s_frames
        x_in = F.pad(x_t, (0, 0, 0, pad_s)) if pad_s else x_t
        cos, sin = self.rope_cos[:, :s_pad], self.rope_sin[:, :s_pad]
        x = self.in_proj(x_in).expand(bsz, s_pad, D).contiguous()

        for i, block in enumerate(self.dit_blocks):
            a_sh, a_sc, a_gt, m_sh, m_sc, m_gt = (
                self.step_adaln[step_idx, i, 0],
                self.step_adaln[step_idx, i, 1],
                self.step_adaln[step_idx, i, 2],
                self.step_adaln[step_idx, i, 3],
                self.step_adaln[step_idx, i, 4],
                self.step_adaln[step_idx, i, 5],
            )
            xi8, xs = _jit_adaln_quant_i8(x, a_sh, a_sc, eps)
            qkvg_i32 = torch._int_mm(xi8, block["qkvg"][0])
            q_r, k_r, v_r, gate_raw = _jit_dequant_qkvg_rotary(
                qkvg_i32,
                xs,
                block["qkvg"][1],
                block["q_norm_w"],
                block["k_norm_w"],
                cos,
                sin,
                bsz,
                s_pad,
                H,
                Dh,
                eps,
            )
            tk, tv = k_all[i : i + 1, :, :lf, :], v_all[i : i + 1, :, :lf, :]
            uk, uv = k_all[i : i + 1, :, lf:, :], v_all[i : i + 1, :, lf:, :]
            vk_pair = self.voice_kv[i] if self.has_voice else None
            stk_pair = self.style_kv[i] if self.has_style else None

            attn_outs = []
            for bi, bm in enumerate(branches):
                qi = q_r[bi : bi + 1]
                ki = k_r[bi : bi + 1, :, :s_frames, :]
                vi = v_r[bi : bi + 1, :, :s_frames, :]
                ks = [ki]
                vs = [vi]
                if bm == "tag":
                    ks.append(uk)
                    vs.append(uv)
                elif bm != "text":
                    ks.append(tk)
                    vs.append(tv)
                if vk_pair is not None and bm != "voice":
                    ks.append(vk_pair[0])
                    vs.append(vk_pair[1])
                if stk_pair is not None and bm != "style":
                    ks.append(stk_pair[0])
                    vs.append(stk_pair[1])
                attn_outs.append(
                    F.scaled_dot_product_attention(qi, torch.cat(ks, 2), torch.cat(vs, 2))
                )
            y = torch.cat(attn_outs, 0).transpose(1, 2).reshape(bsz, s_pad, D)
            yi8, ys = _jit_sigmoid_smooth_quant_i8(y, gate_raw, block["wo_inv_s"])
            o_i32 = torch._int_mm(yi8, block["wo"][0])
            x = _jit_dequant_gate_add(x, o_i32, ys, block["wo"][1], a_gt)

            mi8, ms = _jit_adaln_quant_i8(x, m_sh, m_sc, eps)
            o13_i32 = torch._int_mm(mi8, block["w13"][0])
            hi8, hs = _jit_dequant_swiglu_quant_i8(o13_i32, ms, block["w13"][1])
            o2_i32 = torch._int_mm(hi8, block["w2"][0])
            x = _jit_dequant_gate_add(x, o2_i32, hs, block["w2"][1], m_gt)

        out = self.out_proj(self.out_norm(x))
        return out[:, :s_frames, :]

    def _build_branch_mask(
        self,
        branches: tuple[str, ...],
        *,
        lf: int,
        lu: int,
        target_frames: int,
        t_pad: int,
        kv_len: int,
    ) -> torch.Tensor:
        v_len = self.voice_len
        c_len = self.fixed_ctx_len
        s_off = c_len + t_pad
        mask = torch.zeros((len(branches), 1, 1, kv_len), device=self.device, dtype=torch.bool)
        mask[:, :, :, s_off : s_off + target_frames] = True
        for bi, bm in enumerate(branches):
            if v_len > 0 and bm != "voice":
                mask[bi, :, :, :v_len] = True
            if self.style_len > 0 and bm != "style":
                mask[bi, :, :, v_len:c_len] = True
            if bm == "tag":
                mask[bi, :, :, c_len : c_len + lu] = True
            elif bm != "text":
                mask[bi, :, :, c_len : c_len + lf] = True
        return mask

    # ------------------------------------------------------------------ synthesis
    @torch.inference_mode()
    def synthesize_audio_gpu(
        self,
        text: str,
        req: SamplingRequest | None = None,
        *,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[torch.Tensor, int, int]:
        """Synthesize one text chunk and return ``(wav_gpu (1, samples), used_seed, sample_rate)``."""
        req = self.default_request if req is None else req
        guidance = req.guidance()
        cfg_mode = str(req.cfg_guidance_mode).strip().lower()
        if cfg_mode not in {"alternating", "independent"}:
            raise ValueError(f"Unsupported cfg_guidance_mode={cfg_mode!r}")

        def _check(done: int = 0, total: int = 0) -> None:
            if step_callback is not None:
                step_callback(done, total)

        _check(0, self.num_steps)
        norm_text = normalize_text(str(text), preserve_tags=True).strip()
        if not norm_text:
            raise ValueError("text became empty after normalization.")
        untagged = tag_dropout_text(norm_text)

        # 1. Single batched ModernBERT encode (tagged + untagged).
        t_state, u_state, ids_f_list = self._encode_texts(
            norm_text, untagged, guidance, max_text_len=req.max_text_len
        )
        _check(0, self.num_steps)

        # 2. Fast Duration Predictor.
        target_frames, target_samples = self._predict_frames(t_state, ids_f_list, req)
        lf = int(t_state.shape[1])
        lu = int(u_state.shape[1]) if u_state is not None else 0

        # 3. Single stacked GEMM text K/V projection.
        h_cat = torch.cat([t_state, u_state], dim=1) if u_state is not None else t_state
        k_all, v_all = self._project_text_kv_tensors(h_cat)

        # 4. Initial noise.
        used_seed = secrets.randbits(63) if req.seed is None else int(req.seed)
        rng = torch.Generator(device=self.device).manual_seed(used_seed)
        x_t = torch.randn(
            (1, target_frames, self.latent_dim),
            device=self.device,
            dtype=torch.float32,
            generator=rng,
        )
        if req.truncation_factor is not None:
            x_t = x_t * float(req.truncation_factor)

        # 5. Euler RF sampling with packed CFG + shared-buffer CUDA Graphs.
        has_tag = u_state is not None and guidance.needs_tag_branch
        use_graph = (target_frames <= _MAX_GRAPH_S) and (max(lf, lu) <= _MAX_GRAPH_T)
        use_rescale = req.rescale_k is not None and req.rescale_sigma is not None

        if use_graph:
            s_pad = next(b for b in _S_BUCKETS if b >= target_frames)
            t_pad = next(b for b in _T_BUCKETS if b >= max(lf, lu))
            c_len = self.fixed_ctx_len
            s_off = c_len + t_pad
            kv_len = s_off + s_pad

            # Populate full text K/V into every batch slot once; track per-slot untagged state.
            for slot in range(self._max_b):
                self._sh_K[:, slot, :, c_len : c_len + lf].copy_(k_all[:, :, :lf])
                self._sh_V[:, slot, :, c_len : c_len + lf].copy_(v_all[:, :, :lf])
            slot_is_untagged = [False] * self._max_b
            mask_cache: dict[tuple[str, ...], torch.Tensor] = {}
            cur_branches: tuple[str, ...] | None = None

            for si in range(self.num_steps):
                # Double-buffered event sync keeps 1 step in flight (zero bubble) while
                # capping disconnect abort latency to <= 1 step.
                if step_callback is not None and si >= 2:
                    self._step_events[si & 1].synchronize()
                _check(si, self.num_steps)
                self._sh_x[:, :target_frames].copy_(x_t)
                self._sh_ad.copy_(self.step_adaln[si])

                def _run_graphed(branches: tuple[str, ...]) -> torch.Tensor:
                    nonlocal cur_branches
                    bsz = len(branches)
                    for bi, bm in enumerate(branches):
                        want_untagged = bm == "tag"
                        if want_untagged != slot_is_untagged[bi]:
                            if want_untagged:
                                self._sh_K[:, bi, :, c_len : c_len + lu].copy_(k_all[:, :, lf:])
                                self._sh_V[:, bi, :, c_len : c_len + lu].copy_(v_all[:, :, lf:])
                            else:
                                self._sh_K[:, bi, :, c_len : c_len + lf].copy_(k_all[:, :, :lf])
                                self._sh_V[:, bi, :, c_len : c_len + lf].copy_(v_all[:, :, :lf])
                            slot_is_untagged[bi] = want_untagged

                    if cur_branches != branches:
                        bmask = mask_cache.get(branches)
                        if bmask is None:
                            bmask = self._build_branch_mask(
                                branches,
                                lf=lf,
                                lu=lu,
                                target_frames=target_frames,
                                t_pad=t_pad,
                                kv_len=kv_len,
                            )
                            mask_cache[branches] = bmask
                        self._sh_mask[:bsz, :, :, :kv_len].copy_(bmask)
                        cur_branches = branches

                    entry = self._get_graph(bsz, s_pad, t_pad)
                    entry["graph"].replay()
                    return entry["out"][:, :target_frames]

                v = _eval_cfg_step(
                    si,
                    self.times,
                    guidance,
                    cfg_guidance_mode=cfg_mode,
                    has_tag=has_tag,
                    has_voice=self.has_voice,
                    has_style=self.has_style,
                    run_branches=_run_graphed,
                )
                if use_rescale:
                    v = temporal_score_rescale(
                        v_pred=v,
                        x_t=x_t,
                        t=self.times[si],
                        rescale_k=float(req.rescale_k),
                        rescale_sigma=float(req.rescale_sigma),
                    )
                x_t = x_t + v * self.dt_schedule[si]
                if step_callback is not None:
                    self._step_events[si & 1].record()
        else:
            for si in range(self.num_steps):
                if step_callback is not None and si >= 2:
                    self._step_events[si & 1].synchronize()
                _check(si, self.num_steps)
                v = _eval_cfg_step(
                    si,
                    self.times,
                    guidance,
                    cfg_guidance_mode=cfg_mode,
                    has_tag=has_tag,
                    has_voice=self.has_voice,
                    has_style=self.has_style,
                    run_branches=lambda branches, _x=x_t, _si=si: self._dit_eager_w8a8(
                        _x, _si, branches, k_all, v_all, lf
                    ),
                )
                if use_rescale:
                    v = temporal_score_rescale(
                        v_pred=v,
                        x_t=x_t,
                        t=self.times[si],
                        rescale_k=float(req.rescale_k),
                        rescale_sigma=float(req.rescale_sigma),
                    )
                x_t = x_t + v * self.dt_schedule[si]
                if step_callback is not None:
                    self._step_events[si & 1].record()

        if step_callback is not None:
            self._step_events[(self.num_steps - 1) & 1].synchronize()
        _check(self.num_steps, self.num_steps)

        # 6. Vectorized tail trim + safe right halo before decoding.
        kept_samples = target_samples
        decode_frames = target_frames
        if bool(req.trim_tail):
            flat_frame = int(
                find_flattening_points(
                    x_t,
                    max(1, int(req.tail_window_size)),
                    float(req.tail_std_threshold),
                    float(req.tail_mean_threshold),
                )[0].item()
            )
            flat_samples = flat_frame * self.hop_length
            if flat_samples > 0 and flat_samples < target_samples:
                kept_samples = flat_samples
                decode_frames = min(target_frames, flat_frame + self._trim_halo_frames)

        wav_codec = self.codec.decode_latent(x_t[:, :decode_frames])[0, :, :kept_samples]
        if step_callback is not None:
            self._stage_event.record()
            self._stage_event.synchronize()
        _check(self.num_steps, self.num_steps)

        # 7. Fast GPU SilentCipher watermark + optional direct output resampling.
        if self.watermarker.ready:
            wav_out = self.watermarker.encode_one_gpu(
                wav_codec,
                sample_rate=self.codec_sample_rate,
                dst_sample_rate=self.sample_rate,
            )
        elif self._fallback_resampler is not None:
            wav_out = self._fallback_resampler(wav_codec)
        else:
            wav_out = wav_codec

        return wav_out, used_seed, self.sample_rate

    def synthesize(
        self,
        req: SamplingRequest,
        *,
        log_fn: Callable[[str], None] | None = None,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> SamplingResult:
        """Drop-in ``InferenceRuntime.synthesize`` interface returning a CPU ``SamplingResult``."""
        t0 = time.perf_counter()
        wav_gpu, used_seed, sr = self.synthesize_audio_gpu(
            req.text, req, step_callback=step_callback
        )
        audio_cpu = wav_gpu.detach().to(device="cpu", dtype=torch.float32)
        elapsed = time.perf_counter() - t0
        messages: list[str] = []
        if not self.watermarker.ready:
            msg = (
                "warning: SilentCipher watermark is unavailable; generated audio was not "
                "watermarked."
            )
            messages.append(msg)
            if log_fn is not None:
                log_fn(msg)
        if log_fn is not None:
            log_fn(f"[fast_int8_engine] total_to_decode: {elapsed:.3f} s")
        return SamplingResult(
            audio=audio_cpu,
            audios=[audio_cpu],
            sample_rate=sr,
            stage_timings=[("fast_int8_rf", elapsed)],
            total_to_decode=elapsed,
            used_seed=used_seed,
            messages=messages,
        )

    def synthesize_batch(
        self,
        requests: list[SamplingRequest],
        *,
        log_fn: Callable[[str], None] | None = None,
    ) -> list[SamplingResult]:
        """Synthesize a sequence of requests using the single-utterance CUDA-Graphed path."""
        return [self.synthesize(req, log_fn=log_fn) for req in requests]
