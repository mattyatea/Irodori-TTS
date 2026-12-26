"""Apple Neural Engine (CoreML) DiT accelerator with on-disk .mlmodelc cache and ANE+MPS hybrid CFG.

Compiles the 12-layer (or arbitrary-layer) TextToLatentRFDiT diffusion stack into pure-4D
ANE-native MLPrograms using 1x1 convolutions, spatial-packed batch dimensions ``(1, C, B, S)``,
pre-permuted Half-RoPE weights, dynamic max-abs-scaled RMSNorm (preventing FP16 overflow on
large residual streams), and optional per-channel W8A16 weight compression.

During RF CFG sampling, mask-only branches sharing identical context K/V run together on the
ANE while an independent branch (such as tag-drop with distinct text states, or one branch of
a wide CFG step) can execute concurrently on the Apple Silicon GPU via ``MpsVelocityEngine``.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conditions import Conditions
from .mps_runtime import MpsVelocityEngine, _base_linear, _unwrap_model

ANE_BACKENDS = ("off", "fp16", "w8a16")
_GRAPH_VERSION = "v2"
_TARGET_BUCKETS = (128, 256, 384, 512, 768, 1024, 1500)
_CONTEXT_BUCKETS = (128, 256, 512, 1024, 2048)
_FP16_MASK_NEG = np.float16(-10000.0)


def normalize_ane_backend(value: str | None) -> str:
    mode = "off" if value is None else str(value).strip().lower()
    if mode in {"", "none", "false", "0", "disable", "disabled"}:
        return "off"
    if mode in {"1", "true", "on", "auto"}:
        return "w8a16"
    if mode not in ANE_BACKENDS:
        choices = ", ".join(ANE_BACKENDS)
        raise ValueError(f"Unsupported ane_backend={value!r}. Expected one of: {choices}.")
    return mode


def _select_bucket(length: int, buckets: tuple[int, ...]) -> int:
    for size in buckets:
        if length <= size:
            return size
    return ((length + 31) // 32) * 32


def _ane_cache_dir() -> Path:
    raw = os.environ.get("IRODORI_ANE_CACHE", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "irodori" / "ane"


def _permute_rope_pairs(w: torch.Tensor, heads: int, head_dim: int, axis: int = 0) -> torch.Tensor:
    """Reorder the first half of heads so even dims precede odd dims for contiguous ANE split."""
    half_h = heads // 2
    idx: list[int] = []
    for h in range(heads):
        base = h * head_dim
        if h < half_h:
            idx.extend(range(base, base + head_dim, 2))
            idx.extend(range(base + 1, base + head_dim, 2))
        else:
            idx.extend(range(base, base + head_dim))
    return w.index_select(axis, torch.tensor(idx, dtype=torch.long, device=w.device))


@torch.no_grad()
def _weights_fingerprint(model) -> str:
    """Fast deterministic hash of the DiT weights (sensitive to LoRA merges and checkpoints)."""
    h = hashlib.sha256()
    cfg = model.cfg
    h.update(
        f"{_GRAPH_VERSION}:{cfg.num_layers}:{cfg.model_dim}:{cfg.num_heads}:"
        f"{cfg.mlp_ratio}:{cfg.latent_dim}:{cfg.norm_eps}".encode()
    )

    def _mix(tensor: torch.Tensor) -> None:
        flat = tensor.detach().float().reshape(-1)
        n = flat.numel()
        if n <= 16:
            sample = flat.cpu().numpy()
        else:
            idx = torch.linspace(0, n - 1, 16, device=flat.device).long()
            sample = (
                torch.cat((flat[idx], flat.sum().unsqueeze(0), flat.square().sum().unsqueeze(0)))
                .cpu()
                .numpy()
            )
        h.update(sample.astype(np.float32).tobytes())

    _mix(_base_linear(model.in_proj).weight)
    _mix(_base_linear(model.out_proj).weight)
    _mix(model.out_norm.weight)
    for block in model.blocks:
        a, mlp = block.attention, block.mlp
        for layer in (a.wq, a.wk, a.wv, a.gate, a.wo, mlp.w1, mlp.w2, mlp.w3):
            _mix(_base_linear(layer).weight)
        _mix(a.q_norm.weight)
        _mix(a.k_norm.weight)
    return h.hexdigest()[:16]


def _build_dit_mil(model, *, batch_size: int, seq_len: int, ctx_len: int):
    """Build a pure-4D ANE-optimized CoreML MIL program for ``TextToLatentRFDiT``."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    cfg = model.cfg
    num_layers = cfg.num_layers
    dim = cfg.model_dim
    heads = cfg.num_heads
    head_dim = dim // heads
    latent_dim = cfg.latent_dim
    s_tot = seq_len + ctx_len

    layer_weights = []
    with torch.no_grad():
        for block in model.blocks:
            a = block.attention
            wq = _permute_rope_pairs(
                _base_linear(a.wq).weight.detach().cpu().float(), heads, head_dim, 0
            )
            wk = _permute_rope_pairs(
                _base_linear(a.wk).weight.detach().cpu().float(), heads, head_dim, 0
            )
            wv = _base_linear(a.wv).weight.detach().cpu().float()
            wg = _base_linear(a.gate).weight.detach().cpu().float()
            qkvg = torch.cat((wq, wk, wv, wg), dim=0).numpy()[:, :, None, None].astype(np.float16)

            qn_1 = (
                _permute_rope_pairs(
                    a.q_norm.weight.detach().cpu().float().reshape(dim), heads, head_dim, 0
                )
                .reshape(1, heads, head_dim, 1)
                .numpy()
                .astype(np.float16)
            )
            kn_1 = (
                _permute_rope_pairs(
                    a.k_norm.weight.detach().cpu().float().reshape(dim), heads, head_dim, 0
                )
                .reshape(1, heads, head_dim, 1)
                .numpy()
                .astype(np.float16)
            )
            qn = np.tile(qn_1, (1, batch_size, 1, 1)) if batch_size > 1 else qn_1
            kn = np.tile(kn_1, (1, batch_size, 1, 1)) if batch_size > 1 else kn_1
            wo = (
                _base_linear(a.wo)
                .weight.detach()
                .cpu()
                .float()
                .numpy()[:, :, None, None]
                .astype(np.float16)
            )
            up = (
                torch.cat(
                    (
                        _base_linear(block.mlp.w1).weight.detach().cpu().float(),
                        _base_linear(block.mlp.w3).weight.detach().cpu().float(),
                    ),
                    dim=0,
                )
                .numpy()[:, :, None, None]
                .astype(np.float16)
            )
            down = (
                _base_linear(block.mlp.w2)
                .weight.detach()
                .cpu()
                .float()
                .numpy()[:, :, None, None]
                .astype(np.float16)
            )
            layer_weights.append(
                {"qkvg": qkvg, "wo": wo, "up": up, "down": down, "qn": qn, "kn": kn}
            )

        w_in = (
            _base_linear(model.in_proj)
            .weight.detach()
            .cpu()
            .float()
            .numpy()[:, :, None, None]
            .astype(np.float16)
        )
        b_in = (
            _base_linear(model.in_proj).bias.detach().cpu().float().numpy().astype(np.float16)
            if _base_linear(model.in_proj).bias is not None
            else None
        )
        w_out_norm = (
            model.out_norm.weight.detach()
            .cpu()
            .float()
            .numpy()
            .reshape(1, dim, 1, 1)
            .astype(np.float16)
        )
        w_out = (
            _base_linear(model.out_proj)
            .weight.detach()
            .cpu()
            .float()
            .numpy()[:, :, None, None]
            .astype(np.float16)
        )
        b_out = (
            _base_linear(model.out_proj).bias.detach().cpu().float().numpy().astype(np.float16)
            if _base_linear(model.out_proj).bias is not None
            else None
        )

    def dyn_rms_norm(z, axis: int, dim_size: int, eps_val: float):
        # Dynamic max-abs scaling keeps zn in [-1, 1] and sum(zn^2 / dim) <= 1.0, avoiding
        # both FP16 overflow on late layers (residual peaks > 1400) and underflow on early layers.
        s = mb.add(x=mb.reduce_max(x=mb.abs(x=z), axes=[axis], keep_dims=True), y=np.float16(1e-4))
        zn = mb.real_div(x=z, y=s)
        msq = mb.reduce_sum(
            x=mb.mul(x=mb.mul(x=zn, y=zn), y=np.float16(1.0 / dim_size)),
            axes=[axis],
            keep_dims=True,
        )
        eps_scaled = mb.real_div(
            x=np.float16(eps_val),
            y=mb.add(x=mb.mul(x=s, y=s), y=np.float16(1e-4)),
        )
        return mb.mul(x=zn, y=mb.rsqrt(x=mb.add(x=msq, y=eps_scaled)))

    eps = float(cfg.norm_eps)
    half_h = heads // 2
    scale_val = np.float16(head_dim**-0.5)

    # Keep batch dimension N=1 on every tensor by folding CFG branches into the head channel axis
    # (1, B*H, ...). CoreML's ANE lowering for mb.scaled_dot_product_attention silently drops
    # per-batch attn_mask slices when N > 1, whereas explicit N=1 matmul+add+softmax+matmul
    # preserves exact per-branch masks and runs ~3x faster on the Apple Neural Engine.
    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, latent_dim, batch_size, seq_len), dtype=types.fp16),
            mb.TensorSpec(shape=(1, dim, 6, num_layers), dtype=types.fp16),
            mb.TensorSpec(shape=(1, heads, head_dim // 2, seq_len), dtype=types.fp16),
            mb.TensorSpec(shape=(1, heads, head_dim // 2, seq_len), dtype=types.fp16),
            mb.TensorSpec(shape=(1, heads, head_dim, num_layers * ctx_len), dtype=types.fp16),
            mb.TensorSpec(shape=(1, heads, num_layers * ctx_len, head_dim), dtype=types.fp16),
            mb.TensorSpec(shape=(1, batch_size * heads, 1, s_tot), dtype=types.fp16),
        ],
        opset_version=ct.target.macOS15,
    )
    def prog(x, mod, cos_t, sin_t, ctx_k_t, ctx_v, attn_mask):
        cos_bh = mb.tile(x=cos_t, reps=[1, batch_size, 1, 1]) if batch_size > 1 else cos_t
        sin_bh = mb.tile(x=sin_t, reps=[1, batch_size, 1, 1]) if batch_size > 1 else sin_t
        res = mb.conv(x=x, weight=w_in, bias=b_in)
        for i in range(num_layers):
            w = layer_weights[i]
            m_i = mb.slice_by_index(x=mod, begin=[0, 0, 0, i], end=[1, dim, 6, i + 1])
            s1, sc1, g1, s2, sc2, g2 = mb.split(x=m_i, num_splits=6, axis=2)

            h = mb.add(x=mb.mul(x=dyn_rms_norm(res, 1, dim, eps), y=sc1), y=s1)
            qkvg = mb.conv(x=h, weight=w["qkvg"])
            q, k, v, gate = mb.split(x=qkvg, num_splits=4, axis=1)

            if batch_size > 1:
                q = mb.transpose(x=q, perm=[0, 2, 1, 3])
                k = mb.transpose(x=k, perm=[0, 2, 1, 3])
                v = mb.transpose(x=v, perm=[0, 2, 1, 3])

            q = mb.reshape(x=q, shape=[1, batch_size * heads, head_dim, seq_len])
            k = mb.reshape(x=k, shape=[1, batch_size * heads, head_dim, seq_len])
            v = mb.reshape(x=v, shape=[1, batch_size * heads, head_dim, seq_len])

            q = mb.mul(x=dyn_rms_norm(q, 2, head_dim, eps), y=w["qn"])
            k = mb.mul(x=dyn_rms_norm(k, 2, head_dim, eps), y=w["kn"])

            if half_h > 0:
                q_e, q_o = mb.split(x=q, num_splits=2, axis=2)
                q = mb.concat(
                    values=[
                        mb.sub(x=mb.mul(x=q_e, y=cos_bh), y=mb.mul(x=q_o, y=sin_bh)),
                        mb.add(x=mb.mul(x=q_e, y=sin_bh), y=mb.mul(x=q_o, y=cos_bh)),
                    ],
                    axis=2,
                )
                k_e, k_o = mb.split(x=k, num_splits=2, axis=2)
                k = mb.concat(
                    values=[
                        mb.sub(x=mb.mul(x=k_e, y=cos_bh), y=mb.mul(x=k_o, y=sin_bh)),
                        mb.add(x=mb.mul(x=k_e, y=sin_bh), y=mb.mul(x=k_o, y=cos_bh)),
                    ],
                    axis=2,
                )

            ck_t = mb.slice_by_index(
                x=ctx_k_t,
                begin=[0, 0, 0, i * ctx_len],
                end=[1, heads, head_dim, (i + 1) * ctx_len],
            )
            cv = mb.slice_by_index(
                x=ctx_v,
                begin=[0, 0, i * ctx_len, 0],
                end=[1, heads, (i + 1) * ctx_len, head_dim],
            )
            if batch_size > 1:
                ck_t = mb.tile(x=ck_t, reps=[1, batch_size, 1, 1])
                cv = mb.tile(x=cv, reps=[1, batch_size, 1, 1])

            k_all_t = mb.concat(values=[k, ck_t], axis=3)
            v_all = mb.concat(values=[mb.transpose(x=v, perm=[0, 1, 3, 2]), cv], axis=2)
            q_t = mb.transpose(x=q, perm=[0, 1, 3, 2])
            scores = mb.matmul(x=mb.mul(x=q_t, y=scale_val), y=k_all_t)
            scores = mb.add(x=scores, y=attn_mask)
            probs = mb.softmax(x=scores, axis=-1)
            y = mb.matmul(x=probs, y=v_all)

            y = mb.transpose(x=y, perm=[0, 1, 3, 2])
            if batch_size > 1:
                y = mb.transpose(
                    x=mb.reshape(x=y, shape=[1, batch_size, dim, seq_len]), perm=[0, 2, 1, 3]
                )
            else:
                y = mb.reshape(x=y, shape=[1, dim, 1, seq_len])

            attn_out = mb.conv(x=mb.mul(x=y, y=mb.sigmoid(x=gate)), weight=w["wo"])
            res = mb.add(x=res, y=mb.mul(x=attn_out, y=g1))

            h2 = mb.add(x=mb.mul(x=dyn_rms_norm(res, 1, dim, eps), y=sc2), y=s2)
            u1, u3 = mb.split(x=mb.conv(x=h2, weight=w["up"]), num_splits=2, axis=1)
            mlp_out = mb.conv(x=mb.mul(x=mb.silu(x=u1), y=u3), weight=w["down"])
            res = mb.add(x=res, y=mb.mul(x=mlp_out, y=g2))

        return mb.conv(
            x=mb.mul(x=dyn_rms_norm(res, 1, dim, eps), y=w_out_norm),
            weight=w_out,
            bias=b_out,
            name="velocity",
        )

    return prog


class _AneBoundPhase:
    """Bound phase executing each CFG branch on the compiled B=1 ANE model, optionally paired
    with an MPS GPU branch when hybrid mode is explicitly enabled."""

    def __init__(
        self,
        engine: AneVelocityEngine,
        *,
        ane_model,
        branch_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        seq_len: int,
        seq_bucket: int,
        ctx_bucket: int,
        cos_np: np.ndarray,
        sin_np: np.ndarray,
        target_mask: torch.Tensor,
        all_target_valid: bool,
        gpu_phase=None,
        gpu_row_offset: int = 0,
    ) -> None:
        self.engine = engine
        self.ane_model = ane_model
        self.branch_specs = branch_specs
        self.ane_b = len(branch_specs)
        self.seq_len = seq_len
        self.seq_bucket = seq_bucket
        self.ctx_bucket = ctx_bucket
        self.cos_np = cos_np
        self.sin_np = sin_np
        self.target_mask = target_mask
        self.all_target_valid = all_target_valid
        self.gpu_phase = gpu_phase
        self.gpu_row_offset = gpu_row_offset
        self.device = target_mask.device
        self.dtype = engine.base_model.dtype

        latent_dim = engine.base_model.cfg.latent_dim
        self._x_buf = np.zeros((1, latent_dim, 1, seq_bucket), dtype=np.float16)
        self._out_buf = np.empty((self.ane_b, seq_len, latent_dim), dtype=np.float16)
        self._output_name = "velocity"

    def _run_ane_branches(self, x_cpu: np.ndarray, shared_x: bool, ane_mod_np: np.ndarray):
        if shared_x:
            self._x_buf[0, :, 0, : self.seq_len] = x_cpu[0].T
        for r, (ck, cv, mask_row) in enumerate(self.branch_specs):
            if not shared_x:
                self._x_buf[0, :, 0, : self.seq_len] = x_cpu[r].T
            raw = self.ane_model.predict(
                {
                    "x": self._x_buf,
                    "mod": ane_mod_np,
                    "cos_t": self.cos_np,
                    "sin_t": self.sin_np,
                    "ctx_k_t": ck,
                    "ctx_v": cv,
                    "attn_mask": mask_row,
                }
            )[self._output_name]
            self._out_buf[r] = raw[0, :, 0, : self.seq_len].T
        return self._out_buf

    def __call__(
        self, x: torch.Tensor, modulation: torch.Tensor, *, borrow: bool = False
    ) -> torch.Tensor:
        del borrow
        if isinstance(modulation, tuple):
            mps_mod, ane_mod_np = modulation
        else:
            mps_mod = modulation
            ane_mod_np = (
                modulation.detach()
                .float()
                .permute(2, 1, 0)
                .unsqueeze(0)
                .cpu()
                .numpy()
                .astype(np.float16)
            )

        # In single-item CFG, rf.py expands x_t to (B_total, S, C) with stride(0) == 0.
        shared_x = self.ane_b == 1 or x.stride(0) == 0
        x_slice = x[:1] if shared_x else x[: self.ane_b]
        x_cpu = x_slice.detach().to(device="cpu", dtype=torch.float16).numpy()

        if self.gpu_phase is not None:
            x_gpu = x[self.gpu_row_offset :].contiguous()
            future = self.engine._executor.submit(
                self._run_ane_branches, x_cpu, shared_x, ane_mod_np
            )
            gpu_out = self.gpu_phase(x_gpu, mps_mod)
            torch.mps.synchronize()
            ane_np = future.result()
            ane_out = torch.from_numpy(ane_np).to(device=self.device, dtype=self.dtype)
            out = torch.cat((ane_out, gpu_out), dim=0)
        else:
            ane_np = self._run_ane_branches(x_cpu, shared_x, ane_mod_np)
            out = torch.from_numpy(ane_np).to(device=self.device, dtype=self.dtype)

        if not self.all_target_valid:
            out = out * self.target_mask[:, :, None]
        return out


class AneVelocityEngine:
    """CoreML Apple Neural Engine DiT engine backed by ``MpsVelocityEngine`` for conditioning
    and hybrid CFG branch execution."""

    fused = False
    reusable_phases = True

    def __init__(
        self,
        model: nn.Module,
        *,
        backend: str = "w8a16",
        mps_engine: MpsVelocityEngine | None = None,
    ) -> None:
        self.model = model
        self.base_model = _unwrap_model(model)
        self.backend = normalize_ane_backend(backend)
        if self.backend == "off":
            raise ValueError("AneVelocityEngine requires backend='fp16' or 'w8a16'.")
        self.mps = mps_engine if mps_engine is not None else MpsVelocityEngine(model)
        # Pure ANE keeps all CFG branches on identical FP16 arithmetic (avoiding cross-hardware
        # rounding amplification across CFG subtractions) and avoids MPS/CoreML lock contention.
        self._hybrid = os.environ.get("IRODORI_ANE_HYBRID", "0").strip() == "1"
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._compiled: dict[tuple[str, int, int, int], object] = {}
        self._fingerprint: str | None = None
        self._schedule_key: tuple | None = None
        self._ane_mod_table: list[tuple[torch.Tensor, np.ndarray]] | None = None
        self.weights_changed()

    def close(self) -> None:
        self._executor.shutdown(wait=False)
        self._compiled.clear()

    def weights_changed(self) -> None:
        """Refresh weight fingerprint and invalidate schedules after a LoRA switch."""
        self.mps.weights_changed()
        self._fingerprint = None
        self._schedule_key = None
        self._ane_mod_table = None

    def _get_fingerprint(self) -> str:
        if self._fingerprint is None:
            self._fingerprint = _weights_fingerprint(self.base_model)
        return self._fingerprint

    def _get_compiled_model(self, *, batch_size: int, seq_len: int, ctx_len: int):
        import coremltools as ct

        fp = self._get_fingerprint()
        mem_key = (fp, batch_size, seq_len, ctx_len)
        cached = self._compiled.get(mem_key)
        if cached is not None:
            return cached

        cache_root = _ane_cache_dir() / f"{fp}_{self.backend}"
        cache_root.mkdir(parents=True, exist_ok=True)
        modelc_path = cache_root / f"dit_b{batch_size}_s{seq_len}_c{ctx_len}.mlmodelc"

        if modelc_path.is_dir():
            ml = ct.models.CompiledMLModel(
                str(modelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE
            )
            self._compiled[mem_key] = ml
            return ml

        print(
            f"[ane] compiling CoreML {self.backend} DiT (B={batch_size}, S={seq_len}, S_ctx={ctx_len}) "
            f"-> {modelc_path}",
            flush=True,
        )
        prog = _build_dit_mil(
            self.base_model, batch_size=batch_size, seq_len=seq_len, ctx_len=ctx_len
        )
        ml = ct.convert(
            prog,
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=ct.target.macOS15,
        )
        if self.backend == "w8a16":
            import coremltools.optimize.coreml as cto

            op_cfg = cto.OpLinearQuantizerConfig(
                mode="linear_symmetric", dtype="int8", granularity="per_channel"
            )
            ml = cto.linear_quantize_weights(
                ml, config=cto.OptimizationConfig(global_config=op_cfg)
            )
        with tempfile.TemporaryDirectory() as tmp:
            pkg_path = Path(tmp) / "model.mlpackage"
            ml.save(str(pkg_path))
            compiled_tmp = Path(ct.utils.compile_model(str(pkg_path)))
            try:
                staging = cache_root / f".tmp_{os.getpid()}_{modelc_path.name}"
                if staging.exists():
                    shutil.rmtree(staging)
                shutil.copytree(compiled_tmp, staging)
                if modelc_path.exists():
                    shutil.rmtree(modelc_path)
                staging.rename(modelc_path)
            finally:
                if compiled_tmp.exists():
                    shutil.rmtree(compiled_tmp, ignore_errors=True)
        ml_compiled = ct.models.CompiledMLModel(
            str(modelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE
        )
        self._compiled[mem_key] = ml_compiled
        return ml_compiled

    def precompile_buckets(
        self,
        *,
        batch_sizes: tuple[int, ...] = (1,),
        target_buckets: tuple[int, ...] = (128, 256, 384),
        context_buckets: tuple[int, ...] = (128,),
    ) -> None:
        """Warm the on-disk .mlmodelc cache for common shapes ahead of inference."""
        for s in target_buckets:
            for c in context_buckets:
                for b in batch_sizes:
                    self._get_compiled_model(batch_size=b, seq_len=s, ctx_len=c)

    def encode_conditions(
        self,
        batch: dict[str, torch.Tensor],
        *,
        has_reference: bool,
        has_voice: bool,
        has_style: bool,
    ) -> Conditions:
        return self.mps.encode_conditions(
            batch, has_reference=has_reference, has_voice=has_voice, has_style=has_style
        )

    def modulations(
        self, times: torch.Tensor, schedule: tuple
    ) -> list[tuple[torch.Tensor, np.ndarray]]:
        if self._schedule_key != schedule or self._ane_mod_table is None:
            mps_table = self.mps.modulations(times, schedule)  # (steps, L, 6, D)
            # Pre-convert per-step modulation arrays to ANE (1, D, 6, L) fp16 once per schedule!
            ane_all = (
                mps_table.detach()
                .float()
                .permute(0, 3, 2, 1)  # (steps, D, 6, L)
                .cpu()
                .numpy()
                .astype(np.float16)
            )
            self._ane_mod_table = [
                (mps_table[i], np.ascontiguousarray(ane_all[i : i + 1]))
                for i in range(mps_table.shape[0])
            ]
            self._schedule_key = schedule
        return self._ane_mod_table

    def _pack_ctx_for_ane(
        self, unique_k: torch.Tensor, unique_v: torch.Tensor, row_index: int, ctx_bucket: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pack one row's context K/V (L, H, S_ctx_raw, Dh) into ANE 4D arrays."""
        cfg = self.base_model.cfg
        heads = cfg.num_heads
        head_dim = cfg.model_dim // heads
        dim = cfg.model_dim

        # unique_k[row_index]: (L, H, S_ctx_raw, Dh)
        k_row = unique_k[row_index].detach().cpu().float()
        v_row = unique_v[row_index].detach().cpu().float()
        num_layers, _, raw_len, _ = k_row.shape

        # Permute first half of heads' even/odd dims on K to match pre-permuted Q in ANE MIL.
        k_flat = k_row.permute(0, 2, 1, 3).reshape(num_layers, raw_len, dim)
        k_perm = _permute_rope_pairs(k_flat, heads, head_dim, axis=2).reshape(
            num_layers, raw_len, heads, head_dim
        )
        # -> (L, H, Dh, raw_len)
        k_t = k_perm.permute(0, 2, 3, 1)
        # v_row: (L, H, raw_len, Dh)
        if ctx_bucket > raw_len:
            k_t = F.pad(k_t, (0, ctx_bucket - raw_len))
            v_row = F.pad(v_row, (0, 0, 0, ctx_bucket - raw_len))

        # Concatenate layers along context length axis:
        # ctx_k_t: (1, H, Dh, L * ctx_bucket)
        # ctx_v:   (1, H, L * ctx_bucket, Dh)
        ctx_k_np = (
            k_t.permute(1, 2, 0, 3)
            .reshape(1, heads, head_dim, num_layers * ctx_bucket)
            .contiguous()
            .numpy()
            .astype(np.float16)
        )
        ctx_v_np = (
            v_row.permute(1, 0, 2, 3)
            .reshape(1, heads, num_layers * ctx_bucket, head_dim)
            .contiguous()
            .numpy()
            .astype(np.float16)
        )
        return ctx_k_np, ctx_v_np

    def bind(
        self,
        conditions: Conditions,
        mask: torch.Tensor,
        *,
        shared_rows: int | None = None,
        tag_rows: int = 0,
    ):
        """Bind a CFG phase to ANE (or ANE + MPS GPU hybrid), falling back to MPS when needed."""
        self.mps._ensure_packed()
        bsz, seq_len = mask.shape
        starts = conditions.target_start

        # ANE graph shares one (cos, sin) and one base context row across all packed branches.
        # Single-item requests (including CFG with up to 5 branches) always satisfy this!
        can_ane = (
            (shared_rows == 1 or (shared_rows is None and bsz == 1))
            and (bsz == 1 or bool((starts == starts[0]).all()))
            and tag_rows in (0, 1)
        )
        if not can_ane:
            mps_phase = self.mps.bind(conditions, mask, shared_rows=shared_rows, tag_rows=tag_rows)

            def _mps_fallback(x, modulation, *, borrow=False):
                mps_mod = modulation[0] if isinstance(modulation, tuple) else modulation
                return mps_phase(x, mps_mod, borrow=borrow)

            return _mps_fallback

        # Identify active non-empty conditions.
        cond_pairs = (
            ("text", conditions.text_mask),
            ("speaker", conditions.speaker_mask),
            ("voice", conditions.voice_mask),
            ("style", conditions.style_mask),
            ("latent", conditions.prefix_mask),
        )
        active_names = [name for name, m in cond_pairs if m.shape[1] > 0 and bool(m.any())]
        active_masks = [m for name, m in cond_pairs if name in active_names]

        # Project unique context row 0 (and optional tag-drop row at bsz - 1).
        if tag_rows == 1:
            rows_idx = torch.tensor([0, bsz - 1], device=mask.device, dtype=torch.long)
            unique_cond = conditions.index(rows_idx)
            unique_k, unique_v = self.mps._project_unique_context(unique_cond, 2, active_names)
        else:
            unique_k, unique_v = self.mps._project_unique_context(conditions, 1, active_names)

        raw_ctx = unique_k.shape[3]
        seq_bucket = _select_bucket(seq_len, _TARGET_BUCKETS)
        ctx_bucket = _select_bucket(max(1, raw_ctx), _CONTEXT_BUCKETS)

        cfg = self.base_model.cfg
        heads = cfg.num_heads
        half_h = heads // 2
        head_dim = cfg.model_dim // heads
        start0 = int(starts[0].item())
        pos = torch.arange(start0, start0 + seq_bucket, dtype=torch.float32)
        inv = 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        ang = pos[:, None] * inv[None, :]
        cos_np = np.ones((1, heads, head_dim // 2, seq_bucket), dtype=np.float16)
        sin_np = np.zeros((1, heads, head_dim // 2, seq_bucket), dtype=np.float16)
        if half_h > 0:
            cos_np[0, :half_h] = ang.cos().T.numpy().astype(np.float16)
            sin_np[0, :half_h] = ang.sin().T.numpy().astype(np.float16)

        # Construct per-row attention mask expanded across heads: (bsz, heads, 1, s_tot) fp16
        s_tot = seq_bucket + ctx_bucket
        target_valid = F.pad(mask.cpu(), (0, seq_bucket - seq_len))
        if active_masks:
            ctx_valid_raw = torch.cat([m.cpu() for m in active_masks], dim=1)
            ctx_valid = F.pad(ctx_valid_raw, (0, ctx_bucket - raw_ctx))
        else:
            ctx_valid = torch.zeros(bsz, ctx_bucket, dtype=torch.bool)
        valid_all = torch.cat((target_valid, ctx_valid), dim=1).numpy()
        row_mask_np = np.where(valid_all, np.float16(0.0), _FP16_MASK_NEG)
        full_mask_np = np.repeat(row_mask_np[:, None, :], heads, axis=1)

        ane_shared_b = bsz - tag_rows
        ctx_k_np, ctx_v_np = self._pack_ctx_for_ane(unique_k, unique_v, 0, ctx_bucket)

        # Always run on the single B=1 ANE program: B=1 already saturates the 16-core Apple
        # Neural Engine (~12 ms/call at S=128), avoids CoreML's B>1 CPU fallback/slow compile
        # on multi-head matmul, cuts disk cache 3x, and guarantees exact per-branch mask isolation.
        gpu_phase = None
        gpu_row_offset = bsz
        mps_fast_half = self.base_model.dtype in (torch.float16, torch.bfloat16)

        branch_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if tag_rows == 1:
            if self._hybrid:
                gpu_row_offset = bsz - 1
                tail_cond = conditions.index(torch.tensor([bsz - 1], device=mask.device))
                gpu_phase = self.mps.bind(tail_cond, mask[bsz - 1 : bsz], shared_rows=1, tag_rows=0)
                for r in range(ane_shared_b):
                    m_r = np.ascontiguousarray(full_mask_np[r : r + 1].reshape(1, heads, 1, s_tot))
                    branch_specs.append((ctx_k_np, ctx_v_np, m_r))
            else:
                for r in range(ane_shared_b):
                    m_r = np.ascontiguousarray(full_mask_np[r : r + 1].reshape(1, heads, 1, s_tot))
                    branch_specs.append((ctx_k_np, ctx_v_np, m_r))
                ex_k, ex_v = self._pack_ctx_for_ane(unique_k, unique_v, 1, ctx_bucket)
                ex_m = np.ascontiguousarray(full_mask_np[bsz - 1 : bsz].reshape(1, heads, 1, s_tot))
                branch_specs.append((ex_k, ex_v, ex_m))
        elif self._hybrid and mps_fast_half and ane_shared_b >= 3:
            gpu_row_offset = ane_shared_b - 1
            tail_cond = conditions.index(torch.tensor([gpu_row_offset], device=mask.device))
            gpu_phase = self.mps.bind(
                tail_cond, mask[gpu_row_offset : gpu_row_offset + 1], shared_rows=1, tag_rows=0
            )
            for r in range(gpu_row_offset):
                m_r = np.ascontiguousarray(full_mask_np[r : r + 1].reshape(1, heads, 1, s_tot))
                branch_specs.append((ctx_k_np, ctx_v_np, m_r))
        else:
            for r in range(ane_shared_b):
                m_r = np.ascontiguousarray(full_mask_np[r : r + 1].reshape(1, heads, 1, s_tot))
                branch_specs.append((ctx_k_np, ctx_v_np, m_r))

        ane_model = self._get_compiled_model(batch_size=1, seq_len=seq_bucket, ctx_len=ctx_bucket)
        return _AneBoundPhase(
            self,
            ane_model=ane_model,
            branch_specs=branch_specs,
            seq_len=seq_len,
            seq_bucket=seq_bucket,
            ctx_bucket=ctx_bucket,
            cos_np=cos_np,
            sin_np=sin_np,
            target_mask=mask,
            all_target_valid=bool(mask.all()),
            gpu_phase=gpu_phase,
            gpu_row_offset=gpu_row_offset,
        )
