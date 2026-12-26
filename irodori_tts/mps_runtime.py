"""Apple Silicon (MPS) fused inference engine for DiT sampling and DACVAE decoding.

Mirrors the non-CUDA-specific optimizations of ``velocity_graphs.py`` (joined projections,
precomputed timestep modulation tables, shared context K/V across CFG branches, precomputed
RoPE factors and float additive attention masks) backed by fused Metal compute shaders from
``mps_kernels.py``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import mps_kernels as mk
from .conditions import CONDITION_NAMES, Conditions
from .layers import half_rotary
from .model import TextToLatentRFDiT


def _base_linear(module: nn.Module) -> nn.Linear:
    """Return the underlying nn.Linear even when wrapped by a PEFT LoraLayer."""
    getter = getattr(module, "get_base_layer", None)
    if callable(getter):
        return getter()
    return module


def _unwrap_model(model: nn.Module) -> TextToLatentRFDiT:
    """Return the underlying TextToLatentRFDiT when wrapped by PeftModel."""
    base = getattr(model, "base_model", None)
    if base is not None and hasattr(base, "model"):
        return base.model
    return model


@torch.no_grad()
def _join_block_projections(blocks: nn.ModuleList) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Join each block's (wq, wk, wv, gate) and (w1, w3) weights once as contiguous views."""

    def join(*layers: nn.Module) -> torch.Tensor:
        linears = [_base_linear(layer) for layer in layers]
        weight = torch.cat([layer.weight for layer in linears], dim=0).contiguous()
        for layer, view in zip(linears, weight.chunk(len(linears), dim=0), strict=True):
            layer.weight.set_(view)
        return weight

    result = []
    for block in blocks:
        attn, mlp = block.attention, block.mlp
        result.append((join(attn.wq, attn.wk, attn.wv, attn.gate), join(mlp.w1, mlp.w3)))
    return result


class MetalSnake1d(nn.Module):
    """Drop-in replacement for DACVAE Snake1d backed by a fused Metal shader on MPS."""

    def __init__(self, alpha: nn.Parameter) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "mps" and x.dtype in (torch.float32, torch.float16, torch.bfloat16):
            return mk.snake1d(x, self.alpha)
        alpha = self.alpha
        return x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)


class MpsFastConvTranspose1d(nn.Module):
    """Exact ConvTranspose1d(K=2*S, stride=S, padding=S/2) via MPS GEMM + fused Metal overlap-add.

    PyTorch's MPS ConvTranspose1d runs at <6% of Apple Silicon GPU throughput on large strides
    (S=12, 10, 8). Rewriting the kernel as ``F.linear`` onto Apple's SIMDgroup matrix units
    followed by a single-pass Metal overlap-add/crop/bias shader achieves 5x-10x speedup with
    identical output.
    """

    def __init__(self, layer: nn.ConvTranspose1d) -> None:
        super().__init__()
        stride = int(layer.stride[0])
        padding = int(layer.padding[0])
        c_in, c_out, k = layer.weight.shape
        if k != 2 * stride or stride % 2 != 0 or padding != stride // 2:
            raise ValueError(
                f"MpsFastConvTranspose1d requires K=2*S (even S) and P=S//2, got K={k} S={stride} P={padding}."
            )
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.stride = stride
        self.padding = padding
        # Pack (C_in, C_out, 2*S) -> (2*C_out*S, C_in) so F.linear outputs (B, T, 2, C_out, S).
        w_gemm = (
            layer.weight.detach()
            .view(c_in, c_out, 2, stride)
            .permute(2, 1, 3, 0)
            .reshape(2 * c_out * stride, c_in)
            .contiguous()
        )
        self.w_gemm = nn.Parameter(w_gemm, requires_grad=False)
        self.bias = (
            nn.Parameter(layer.bias.detach().contiguous(), requires_grad=False)
            if layer.bias is not None
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, t_in = x.shape
        y = F.linear(x.transpose(1, 2).contiguous(), self.w_gemm)
        if x.device.type == "mps" and x.dtype in (torch.float32, torch.float16, torch.bfloat16):
            return mk.conv_transpose_overlap_add(
                y,
                self.bias,
                t_in=t_in,
                c_out=self.c_out,
                stride=self.stride,
                padding=self.padding,
            )
        # Exact CPU / fallback path.
        s, p = self.stride, self.padding
        yv = y.view(b, t_in, 2, self.c_out, s)
        out = yv.new_zeros(b, self.c_out, (t_in + 1) * s)
        out[:, :, : t_in * s] = yv[:, :, 0].permute(0, 2, 1, 3).reshape(b, self.c_out, t_in * s)
        out[:, :, s:] += yv[:, :, 1].permute(0, 2, 1, 3).reshape(b, self.c_out, t_in * s)
        out = out[:, :, p : p + t_in * s]
        if self.bias is not None:
            out = out + self.bias[None, :, None]
        return out


def prepare_mps_codec(model: nn.Module) -> None:
    """Optimize a loaded DACVAE model in place for Apple Silicon MPS inference.

    Removes unused auxiliary layers from DecoderBlock (preserving exact output), folds
    weight_norm into plain convolution weights, replaces Snake1d with fused Metal shaders,
    and replaces strided ConvTranspose1d upsamplers with GEMM + Metal overlap-add.
    """
    from dacvae.model.dacvae import DecoderBlock
    from dacvae.nn.layers import Snake1d

    for module in model.modules():
        if isinstance(module, DecoderBlock):
            if module._chunk_size == 2 and len(module.block) == 12:
                for index in (2, 3, 6, 7, 10, 11):
                    module.block[index] = nn.Identity()
        if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)) and hasattr(module, "weight_g"):
            nn.utils.remove_weight_norm(module)

    def _replace_ops(mod: nn.Module) -> None:
        for name, child in list(mod.named_children()):
            if isinstance(child, Snake1d):
                setattr(mod, name, MetalSnake1d(child.alpha))
            elif (
                isinstance(child, nn.ConvTranspose1d)
                and child.groups == 1
                and child.dilation == (1,)
                and child.output_padding == (0,)
                and child.stride[0] % 2 == 0
                and child.kernel_size[0] == 2 * child.stride[0]
                and child.padding[0] == child.stride[0] // 2
            ):
                setattr(mod, name, MpsFastConvTranspose1d(child))
            else:
                _replace_ops(child)

    _replace_ops(model)


class _MpsBoundPhase:
    """Precomputed context K/V buffers, float attention mask and RoPE tables for one CFG phase."""

    def __init__(
        self,
        engine: MpsVelocityEngine,
        *,
        k_bufs: list[torch.Tensor],
        v_bufs: list[torch.Tensor],
        attn_mask: torch.Tensor | None,
        target_mask: torch.Tensor,
        all_target_valid: bool,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
        batch_size: int,
        seq_len: int,
    ) -> None:
        self.engine = engine
        self.k_bufs = k_bufs
        self.v_bufs = v_bufs
        self.attn_mask = attn_mask
        self.target_mask = target_mask
        self.all_target_valid = all_target_valid
        self.cos_t = cos_t
        self.sin_t = sin_t
        self.batch_size = batch_size
        self.seq_len = seq_len

        model = engine.base_model
        cfg = model.cfg
        heads = cfg.num_heads
        head_dim = cfg.model_dim // heads
        mlp_dim = int(cfg.model_dim * cfg.mlp_ratio)
        dev = model.device
        dt = model.dtype

        self.q_tmp = torch.empty(batch_size, heads, seq_len, head_dim, device=dev, dtype=dt)
        self.h_tmp = torch.empty(batch_size, seq_len, cfg.model_dim, device=dev, dtype=dt)
        self.y_tmp = torch.empty(batch_size, seq_len, cfg.model_dim, device=dev, dtype=dt)
        self.sw_tmp = torch.empty(batch_size, seq_len, mlp_dim, device=dev, dtype=dt)
        self.dummy_upd = torch.empty(1, device=dev, dtype=dt)
        self.dummy_shift = torch.empty(1, device=dev, dtype=dt)

    def __call__(
        self, x: torch.Tensor, modulation: torch.Tensor, *, borrow: bool = False
    ) -> torch.Tensor:
        del borrow
        engine = self.engine
        model = engine.base_model
        cfg = model.cfg
        heads = cfg.num_heads
        head_dim = cfg.model_dim // heads
        eps = cfg.norm_eps

        res = model.in_proj(x).contiguous()
        upd = self.dummy_upd
        prev_gate = self.dummy_shift
        has_upd = False

        for i, _block in enumerate(model.blocks):
            mod_i = modulation[i]  # (6, D): s1, sc1+1, g1, s2, sc2+1, g2
            s1, sc1, g1, s2, sc2, g2 = mod_i[0], mod_i[1], mod_i[2], mod_i[3], mod_i[4], mod_i[5]
            qkvg_w, up_w = engine.projections[i]
            wo_w, down_w = engine.out_weights[i]
            qn_w, kn_w = engine.norm_weights[i]

            mk.adaln_rmsnorm(
                res,
                upd,
                prev_gate,
                s1,
                sc1,
                self.h_tmp,
                eps=eps,
                has_update=has_upd,
                has_shift=True,
            )
            qkvg = F.linear(self.h_tmp, qkvg_w)
            mk.qkv_norm_rope_scatter(
                qkvg,
                qn_w,
                kn_w,
                self.cos_t,
                self.sin_t,
                self.q_tmp,
                self.k_bufs[i],
                self.v_bufs[i],
                heads=heads,
                head_dim=head_dim,
                eps=eps,
            )
            y = F.scaled_dot_product_attention(
                self.q_tmp, self.k_bufs[i], self.v_bufs[i], attn_mask=self.attn_mask
            ).contiguous()
            mk.transpose_sigmoid_gate(y, qkvg, self.y_tmp, heads=heads, head_dim=head_dim)
            attn_out = F.linear(self.y_tmp, wo_w)

            mk.adaln_rmsnorm(
                res,
                attn_out,
                g1,
                s2,
                sc2,
                self.h_tmp,
                eps=eps,
                has_update=True,
                has_shift=True,
            )
            up = F.linear(self.h_tmp, up_w)
            mk.swiglu(up, self.sw_tmp)
            upd = F.linear(self.sw_tmp, down_w)
            prev_gate = g2
            has_upd = True

        mk.adaln_rmsnorm(
            res,
            upd,
            prev_gate,
            self.dummy_shift,
            engine.out_norm_w,
            self.h_tmp,
            eps=eps,
            has_update=has_upd,
            has_shift=False,
        )
        out = model.out_proj(self.h_tmp)
        if not self.all_target_valid:
            out = out * self.target_mask[:, :, None]
        return out


class MpsVelocityEngine:
    """Reusable Apple Silicon MPS DiT engine with fused Metal shaders and weight packing.

    Exposes the same ``modulations`` / ``bind`` / ``weights_changed`` contract as
    ``VelocityGraphs`` so RF and MeanFlow samplers work identically.
    """

    fused = False
    reusable_phases = True

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.base_model = _unwrap_model(model)
        self.projections = _join_block_projections(self.base_model.blocks)
        self.out_weights: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.norm_weights: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.out_norm_w: torch.Tensor | None = None
        self.context_norm: torch.Tensor | None = None
        self.context_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._schedule_key: tuple | None = None
        self._mod_table: torch.Tensor | None = None
        self._voice_cache: dict[tuple, torch.Tensor] = {}
        self._style_cache: dict[tuple, torch.Tensor] = {}
        self._pack_needed = True
        self.weights_changed()

    def weights_changed(self) -> None:
        """Invalidate packed context projections and schedule caches after a LoRA switch."""
        self._schedule_key = None
        self._mod_table = None
        self._voice_cache.clear()
        self._style_cache.clear()
        self._pack_needed = True

    @torch.no_grad()
    def _ensure_packed(self) -> None:
        if not self._pack_needed:
            return
        model = self.base_model
        blocks = model.blocks
        # Re-join if any parameter storage was replaced (e.g. after device/dtype move).
        if any(
            _base_linear(b.attention.wq).weight.data_ptr() != qkvg.data_ptr()
            or _base_linear(b.mlp.w1).weight.data_ptr() != up.data_ptr()
            for b, (qkvg, up) in zip(blocks, self.projections, strict=True)
        ):
            self.projections = _join_block_projections(blocks)
        self.out_weights = [
            (_base_linear(b.attention.wo).weight, _base_linear(b.mlp.w2).weight) for b in blocks
        ]
        self.norm_weights = [
            (b.attention.q_norm.weight.contiguous(), b.attention.k_norm.weight.contiguous())
            for b in blocks
        ]
        self.out_norm_w = model.out_norm.weight.contiguous()
        self.context_norm = torch.stack([b.attention.k_norm.weight for b in blocks], dim=0)
        for name in (*CONDITION_NAMES, "latent"):
            wk = torch.cat(
                [_base_linear(getattr(b.attention, "wk_" + name)).weight for b in blocks], dim=0
            ).contiguous()
            wv = torch.cat(
                [_base_linear(getattr(b.attention, "wv_" + name)).weight for b in blocks], dim=0
            ).contiguous()
            self.context_weights[name] = (wk, wv)
        self._pack_needed = False

    @staticmethod
    def _caption_cache_key(ids: torch.Tensor, mask: torch.Tensor) -> tuple:
        return (
            tuple(ids.shape),
            ids.detach().cpu().numpy().tobytes(),
            mask.detach().cpu().numpy().tobytes(),
        )

    def encode_conditions(
        self,
        batch: dict[str, torch.Tensor],
        *,
        has_reference: bool,
        has_voice: bool,
        has_style: bool,
    ) -> Conditions:
        """Encode conditions on MPS, caching repeated voice/style captions and batching misses."""
        model = self.base_model
        text = model.encode_text(batch["text_ids"], batch["text_mask"])

        v_key = (
            self._caption_cache_key(batch["voice_ids"], batch["voice_mask"]) if has_voice else None
        )
        s_key = (
            self._caption_cache_key(batch["style_ids"], batch["style_mask"]) if has_style else None
        )
        voice = self._voice_cache.get(v_key) if v_key is not None else None
        style = self._style_cache.get(s_key) if s_key is not None else None

        if has_voice and voice is None and has_style and style is None:
            v_ids, v_mask = batch["voice_ids"], batch["voice_mask"]
            s_ids, s_mask = batch["style_ids"], batch["style_mask"]
            vw, sw = v_ids.shape[1], s_ids.shape[1]
            width = max(vw, sw)
            ids = torch.cat((F.pad(v_ids, (0, width - vw)), F.pad(s_ids, (0, width - sw))), dim=0)
            mask = torch.cat(
                (F.pad(v_mask, (0, width - vw)), F.pad(s_mask, (0, width - sw))), dim=0
            )
            safe_mask = mask.clone()
            safe_mask[:, 0] |= ~safe_mask.any(1)
            hidden = model.pretrained_caption_backbone(ids, safe_mask)
            v_h, s_h = hidden.chunk(2, dim=0)
            voice = model.caption_norm(model.caption_encoder.project(v_h[:, :vw], v_mask))
            style = model.style_norm(model.style_encoder.project(s_h[:, :sw], s_mask))
            if len(self._voice_cache) >= 8:
                self._voice_cache.clear()
            if len(self._style_cache) >= 8:
                self._style_cache.clear()
            self._voice_cache[v_key] = voice
            self._style_cache[s_key] = style
        else:
            if not has_voice:
                voice = text.new_zeros(*batch["voice_mask"].shape, model.cfg.caption_dim)
            elif voice is None:
                voice = model.caption_norm(
                    model._encode_tokens(
                        model.caption_encoder,
                        model.pretrained_caption_backbone,
                        batch["voice_ids"],
                        batch["voice_mask"],
                    )
                )
                if len(self._voice_cache) >= 8:
                    self._voice_cache.clear()
                self._voice_cache[v_key] = voice
            if not has_style:
                style = text.new_zeros(*batch["style_mask"].shape, model.cfg.caption_dim)
            elif style is None:
                style = model.style_norm(
                    model._encode_tokens(
                        model.style_encoder,
                        model.pretrained_caption_backbone,
                        batch["style_ids"],
                        batch["style_mask"],
                    )
                )
                if len(self._style_cache) >= 8:
                    self._style_cache.clear()
                self._style_cache[s_key] = style
        return model.assemble_conditions(
            batch, text, voice, style, has_reference=has_reference, include_prefix=False
        )

    def modulations(self, times: torch.Tensor, schedule: tuple) -> torch.Tensor:
        """Precompute (num_steps, num_layers, 6, model_dim) with scale already offset by +1."""
        if self._schedule_key != schedule or self._mod_table is None:
            model = self.base_model
            delta = None
            if model.cfg.flow_parameterization == "meanflow":
                delta = times[:-1] - times[1:]
            t_in = times[:-1].to(dtype=model.dtype)
            if delta is not None:
                delta = delta.to(dtype=model.dtype)
            cond = model._timestep_condition(t_in, delta, model.dtype)  # (steps, 1, 3*D)
            layers = []
            for block in model.blocks:
                s1, sc1, g1 = block.attention_adaln.modulation(cond)
                s2, sc2, g2 = block.mlp_adaln.modulation(cond)
                layers.append(
                    torch.stack(
                        (
                            s1[:, 0],
                            sc1[:, 0] + 1.0,
                            g1[:, 0],
                            s2[:, 0],
                            sc2[:, 0] + 1.0,
                            g2[:, 0],
                        ),
                        dim=1,
                    )
                )
            # (steps, layers, 6, D)
            self._mod_table = torch.stack(layers, dim=1).contiguous()
            self._schedule_key = schedule
        return self._mod_table

    def _project_unique_context(
        self, conditions: Conditions, unique_rows: int, active_names: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project active conditions for all layers at once: (unique_rows, L, H, S_ctx, Dh)."""
        model = self.base_model
        layers, heads, dim = self.context_norm.shape
        eps = model.cfg.norm_eps
        keys, values = [], []
        for name in active_names:
            wk, wv = self.context_weights[name]
            state = (conditions.prefix if name == "latent" else getattr(conditions, name))[
                :unique_rows
            ]
            if state.shape[1] == 0:
                continue
            shape = (unique_rows, state.shape[1], layers, heads, dim)
            k = F.linear(state, wk).view(shape)
            # Normalize per head in float32 for exact parity with RMSNorm.
            kf = k.float()
            k = (
                kf * torch.rsqrt((kf * kf).mean(dim=-1, keepdim=True) + eps) * self.context_norm
            ).to(state.dtype)
            if name == "latent":
                pos = conditions.prefix_positions[:unique_rows, None].expand(-1, layers, -1)
                k = half_rotary(k.transpose(1, 2).flatten(0, 1), pos.flatten(0, 1))
                k = k.view(unique_rows, layers, -1, heads, dim).transpose(1, 2)
            v = F.linear(state, wv).view(shape)
            # Permute to (unique_rows, layers, heads, seq, dim)
            keys.append(k.permute(0, 2, 3, 1, 4))
            values.append(v.permute(0, 2, 3, 1, 4))
        if not keys:
            empty = conditions.text.new_empty(unique_rows, layers, heads, 0, dim)
            return empty, empty
        return torch.cat(keys, dim=3), torch.cat(values, dim=3)

    def bind(
        self,
        conditions: Conditions,
        mask: torch.Tensor,
        *,
        shared_rows: int | None = None,
        tag_rows: int = 0,
    ) -> _MpsBoundPhase:
        """Prepare context K/V buffers, float attention mask and RoPE cos/sin for one CFG phase."""
        self._ensure_packed()
        model = self.base_model
        cfg = model.cfg
        heads = cfg.num_heads
        head_dim = cfg.model_dim // heads
        bsz, seq_len = mask.shape
        device = mask.device
        dtype = model.dtype

        # Skip conditions that are completely masked across all rows of this phase.
        cond_pairs = (
            ("text", conditions.text_mask),
            ("speaker", conditions.speaker_mask),
            ("voice", conditions.voice_mask),
            ("style", conditions.style_mask),
            ("latent", conditions.prefix_mask),
        )
        active_names = [name for name, m in cond_pairs if m.shape[1] > 0 and bool(m.any())]
        active_masks = [m for name, m in cond_pairs if name in active_names]

        # Project only unique condition rows (base rows + optional tag-drop rows).
        use_shared = (
            shared_rows is not None and shared_rows > 0 and (bsz - tag_rows) % shared_rows == 0
        )
        if use_shared:
            context_rows = shared_rows
            if tag_rows:
                rows_idx = torch.cat(
                    (
                        torch.arange(context_rows, device=device),
                        torch.arange(bsz - tag_rows, bsz, device=device),
                    )
                )
                unique_cond = conditions.index(rows_idx)
            else:
                unique_cond = conditions
            unique_k, unique_v = self._project_unique_context(
                unique_cond, context_rows + tag_rows, active_names
            )
            reps = (bsz - tag_rows) // context_rows
            base_k, base_v = unique_k[:context_rows], unique_v[:context_rows]
            if reps > 1:
                full_k = base_k.repeat(reps, 1, 1, 1, 1)
                full_v = base_v.repeat(reps, 1, 1, 1, 1)
            else:
                full_k, full_v = base_k, base_v
            if tag_rows:
                full_k = torch.cat((full_k, unique_k[context_rows:]), dim=0)
                full_v = torch.cat((full_v, unique_v[context_rows:]), dim=0)
        else:
            full_k, full_v = self._project_unique_context(conditions, bsz, active_names)

        s_ctx = full_k.shape[3]
        s_tot = seq_len + s_ctx
        k_bufs: list[torch.Tensor] = []
        v_bufs: list[torch.Tensor] = []
        for i in range(cfg.num_layers):
            kb = torch.empty(bsz, heads, s_tot, head_dim, device=device, dtype=dtype)
            vb = torch.empty(bsz, heads, s_tot, head_dim, device=device, dtype=dtype)
            if s_ctx > 0:
                kb[:, :, seq_len:].copy_(full_k[:, i])
                vb[:, :, seq_len:].copy_(full_v[:, i])
            k_bufs.append(kb)
            v_bufs.append(vb)

        # Build float additive attention mask (3.4x faster than bool mask on MPS SDPA).
        valid = torch.cat([mask, *active_masks], dim=1) if active_masks else mask
        all_target_valid = bool(mask.all())
        if bool(valid.all()):
            attn_mask = None
        else:
            attn_mask = (
                torch.zeros(bsz, 1, 1, s_tot, device=device, dtype=dtype)
                .masked_fill(~valid[:, None, None, :], float("-inf"))
                .contiguous()
            )

        # Precompute float32 RoPE cos/sin once for all steps of this phase.
        starts = conditions.target_start
        if bsz > 1 and bool((starts == starts[0]).all()):
            starts = starts[:1]
        positions = starts[:, None] + torch.arange(seq_len, device=device)[None]
        inv = 10000.0 ** (
            -torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
        )
        angles = positions.float()[:, :, None] * inv
        cos_t = angles.cos().contiguous()
        sin_t = angles.sin().contiguous()

        return _MpsBoundPhase(
            self,
            k_bufs=k_bufs,
            v_bufs=v_bufs,
            attn_mask=attn_mask,
            target_mask=mask,
            all_target_valid=all_target_valid,
            cos_t=cos_t,
            sin_t=sin_t,
            batch_size=bsz,
            seq_len=seq_len,
        )
