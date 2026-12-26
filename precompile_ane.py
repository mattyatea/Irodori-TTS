#!/usr/bin/env python3
"""Precompile CoreML Apple Neural Engine (.mlmodelc) caches for Irodori-TTS on Apple Silicon.

Compiles only the DiT diffusion stack (without loading DACVAE or SilentCipher) into the
on-disk ANE cache directory (``~/.cache/irodori/ane`` or ``IRODORI_ANE_CACHE``) so later
``infer.py`` and ``gradio_app.py`` runs start immediately with cached ``.mlmodelc`` bundles.

When ``--lora-adapter`` is passed, the adapter is merged in place at the requested
``--model-precision`` (default ``fp16``) so the weight fingerprint matches ``InferenceRuntime``.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path

import torch

from irodori_tts.ane_engine import (
    _TARGET_BUCKETS,
    AneVelocityEngine,
    _ane_cache_dir,
    _select_bucket,
    normalize_ane_backend,
)
from irodori_tts.checkpoint import build_model, load_checkpoint
from irodori_tts.codec import FRAMES_PER_SECOND
from irodori_tts.devices import (
    RUNTIME_PRECISIONS,
    move_module,
    resolve_runtime_dtype,
    supports_coreml_ane,
)
from irodori_tts.inference_runtime import download_hf_checkpoint
from irodori_tts.lora import apply_lora_in_place, is_lora_adapter_dir, load_lora_adapter


def seconds_to_target_buckets(seconds: Sequence[float]) -> tuple[int, ...]:
    """Map target audio lengths in seconds to deduplicated, sorted ANE frame buckets."""
    buckets: list[int] = []
    for raw in seconds:
        sec = float(raw)
        if not math.isfinite(sec) or sec <= 0.0:
            raise ValueError(f"Expected positive finite duration in seconds, got {raw!r}.")
        frames = max(1, math.ceil(sec * FRAMES_PER_SECOND))
        bucket = _select_bucket(frames, _TARGET_BUCKETS)
        if bucket not in buckets:
            buckets.append(bucket)
    return tuple(sorted(buckets))


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def list_ane_cache(cache_dir: Path | None = None) -> list[tuple[Path, int]]:
    """Return ``(modelc_path, size_bytes)`` pairs found under the ANE cache directory."""
    root = _ane_cache_dir() if cache_dir is None else Path(cache_dir).expanduser()
    if not root.is_dir():
        return []
    entries = sorted(p for p in root.glob("*/*.mlmodelc") if p.is_dir())
    return [(entry, _dir_size_bytes(entry)) for entry in entries]


def precompile_ane_cache(
    *,
    checkpoint_path: str | Path,
    ane_backend: str = "w8a16",
    model_precision: str = "fp16",
    lora_adapter: str | Path | None = None,
    target_buckets: Sequence[int] = (128, 256, 384),
    context_buckets: Sequence[int] = (128,),
    cache_dir: str | Path | None = None,
) -> Path:
    """Load the DiT weights (plus optional merged LoRA) and warm the on-disk ANE cache."""
    backend = normalize_ane_backend(ane_backend)
    if backend == "off":
        raise ValueError("precompile_ane.py requires --ane-backend w8a16 or fp16.")
    device = torch.device("mps")
    if not supports_coreml_ane(device):
        raise RuntimeError(
            "CoreML ANE precompilation requires macOS on Apple Silicon with MPS and coremltools. "
            "Install dependencies with `uv sync --extra cpu`."
        )

    targets = tuple(sorted({int(v) for v in target_buckets}))
    contexts = tuple(sorted({int(v) for v in context_buckets}))
    if not targets or any(v <= 0 for v in targets):
        raise ValueError(f"target_buckets must contain positive integers, got {target_buckets!r}.")
    if not contexts or any(v <= 0 for v in contexts):
        raise ValueError(
            f"context_buckets must contain positive integers, got {context_buckets!r}."
        )

    prev_cache_env = os.environ.get("IRODORI_ANE_CACHE")
    if cache_dir is not None:
        os.environ["IRODORI_ANE_CACHE"] = str(Path(cache_dir).expanduser())

    dtype = resolve_runtime_dtype(precision=model_precision, device=device)
    t_start = time.perf_counter()
    try:
        ckpt = load_checkpoint(str(checkpoint_path))
        model = build_model(ckpt).eval()
        move_module(model, device=device, dtype=dtype)

        if lora_adapter is not None:
            adapter_path = Path(lora_adapter).expanduser()
            if not is_lora_adapter_dir(adapter_path):
                raise ValueError(
                    "LoRA adapter directory must contain adapter_config.json and adapter weights: "
                    f"{adapter_path}"
                )
            model = load_lora_adapter(
                model,
                adapter_path,
                is_trainable=False,
                adapter_name="precompile",
                torch_device=str(device),
            )
            model.base_model.disable_adapter_layers()
            originals: dict[torch.Tensor, torch.Tensor] = {}
            apply_lora_in_place(model, "precompile", originals)
            originals.clear()

        engine = AneVelocityEngine(model, backend=backend)
        try:
            fp = engine._get_fingerprint()
            out_dir = _ane_cache_dir() / f"{fp}_{backend}"
            print(
                f"[ane] precompiling backend={backend} precision={model_precision} "
                f"fingerprint={fp} targets={targets} contexts={contexts} -> {out_dir}",
                flush=True,
            )
            engine.precompile_buckets(
                batch_sizes=(1,),
                target_buckets=targets,
                context_buckets=contexts,
            )
        finally:
            engine.close()

        total_mib = _dir_size_bytes(out_dir) / (1024.0 * 1024.0)
        elapsed = time.perf_counter() - t_start
        print(
            f"[ane] ready: {out_dir} ({total_mib:.1f} MiB total, {elapsed:.1f}s)",
            flush=True,
        )
        return out_dir
    finally:
        if cache_dir is not None:
            if prev_cache_env is None:
                os.environ.pop("IRODORI_ANE_CACHE", None)
            else:
                os.environ["IRODORI_ANE_CACHE"] = prev_cache_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Precompile CoreML Apple Neural Engine (.mlmodelc) caches for Irodori-TTS."
    )
    ckpt = parser.add_mutually_exclusive_group(required=False)
    ckpt.add_argument(
        "--checkpoint",
        default=None,
        help="Local model checkpoint path (.safetensors or .pt).",
    )
    ckpt.add_argument(
        "--hf-checkpoint",
        default=None,
        help="Hugging Face checkpoint repo id (e.g. Aratako/Irodori-TTS-v5-Small).",
    )
    parser.add_argument(
        "--lora-adapter",
        default=None,
        help="Optional PEFT LoRA adapter directory to merge before computing the ANE cache.",
    )
    parser.add_argument(
        "--ane-backend",
        choices=("w8a16", "fp16"),
        default="w8a16",
        help="CoreML ANE weight format (default: w8a16).",
    )
    parser.add_argument(
        "--model-precision",
        choices=RUNTIME_PRECISIONS,
        default="fp16",
        help=(
            "Model precision matching the --model-precision you use for inference (default: fp16)."
        ),
    )
    parser.add_argument(
        "--seconds",
        type=float,
        nargs="+",
        default=[5.0, 10.0, 15.0],
        help=(
            "Target audio durations in seconds to map to ANE frame buckets "
            "(default: 5 10 15 -> buckets 128 256 384). Ignored when --target-buckets is set."
        ),
    )
    parser.add_argument(
        "--target-buckets",
        type=int,
        nargs="+",
        default=None,
        help="Explicit target frame buckets (25 fps, e.g. 128 256 384 512).",
    )
    parser.add_argument(
        "--context-buckets",
        type=int,
        nargs="+",
        default=[128],
        help=(
            "Context length buckets in tokens/frames (default: 128; add 256 or 512 when using "
            "long prompts or reference audio)."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Override the ANE cache directory (defaults to IRODORI_ANE_CACHE or ~/.cache/irodori/ane).",
    )
    parser.add_argument(
        "--list-cache",
        action="store_true",
        help="List existing compiled .mlmodelc bundles in the ANE cache directory and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_cache:
        cache_root = (
            _ane_cache_dir() if args.cache_dir is None else Path(args.cache_dir).expanduser()
        )
        entries = list_ane_cache(cache_root)
        if not entries:
            print(f"No ANE cache bundles found in {cache_root}")
            return 0
        total = 0
        print(f"ANE cache directory: {cache_root}")
        for entry, size_bytes in entries:
            total += size_bytes
            rel = entry.relative_to(cache_root)
            print(f"  {rel}  ({size_bytes / (1024.0 * 1024.0):.1f} MiB)")
        print(f"Total: {len(entries)} bundle(s), {total / (1024.0 * 1024.0):.1f} MiB")
        return 0

    if not args.checkpoint and not args.hf_checkpoint:
        parser.error("one of --checkpoint or --hf-checkpoint is required (unless --list-cache).")

    checkpoint_path = (
        download_hf_checkpoint(args.hf_checkpoint) if args.hf_checkpoint else args.checkpoint
    )
    target_buckets = (
        tuple(args.target_buckets)
        if args.target_buckets is not None
        else seconds_to_target_buckets(args.seconds)
    )
    precompile_ane_cache(
        checkpoint_path=checkpoint_path,
        ane_backend=args.ane_backend,
        model_precision=args.model_precision,
        lora_adapter=args.lora_adapter,
        target_buckets=target_buckets,
        context_buckets=args.context_buckets,
        cache_dir=args.cache_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
