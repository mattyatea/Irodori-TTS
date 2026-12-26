"""Tests for Apple Silicon MPS fused Metal kernels, MpsVelocityEngine and CoreML ANE engine."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import precompile_ane
from irodori_tts.ane_engine import AneVelocityEngine, normalize_ane_backend
from irodori_tts.conditions import Conditions
from irodori_tts.devices import (
    list_available_runtime_precisions,
    move_module,
    resolve_runtime_dtype,
    supports_coreml_ane,
    supports_mps_kernels,
)
from irodori_tts.guidance import CfgGuidance
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
from irodori_tts.mps_runtime import MpsFastConvTranspose1d, MpsVelocityEngine
from irodori_tts.rf import sample_euler_rf_cfg
from tests.support import tiny_model

_HAS_MPS = torch.backends.mps.is_available() and supports_mps_kernels(torch.device("mps"))
_HAS_ANE = _HAS_MPS and supports_coreml_ane(torch.device("mps"))


def _make_conditions(cfg, device: torch.device, dtype: torch.dtype) -> Conditions:
    return Conditions(
        text=torch.randn(1, 10, cfg.text_dim, device=device, dtype=dtype),
        text_mask=torch.ones(1, 10, device=device, dtype=torch.bool),
        speaker=torch.randn(1, 6, cfg.speaker_dim, device=device, dtype=dtype),
        speaker_mask=torch.ones(1, 6, device=device, dtype=torch.bool),
        voice=torch.zeros(1, 2, cfg.caption_dim, device=device, dtype=dtype),
        voice_mask=torch.zeros(1, 2, device=device, dtype=torch.bool),
        style=torch.randn(1, 4, cfg.caption_dim, device=device, dtype=dtype),
        style_mask=torch.ones(1, 4, device=device, dtype=torch.bool),
        prefix=torch.zeros(1, 1, cfg.prefix_dim, device=device, dtype=dtype),
        prefix_mask=torch.zeros(1, 1, device=device, dtype=torch.bool),
        prefix_positions=torch.zeros(1, 1, device=device, dtype=torch.long),
        target_start=torch.zeros(1, device=device, dtype=torch.long),
    )


class AppleSiliconConfigTests(unittest.TestCase):
    def test_normalize_ane_backend(self):
        self.assertEqual(normalize_ane_backend("off"), "off")
        self.assertEqual(normalize_ane_backend(None), "off")
        self.assertEqual(normalize_ane_backend("fp16"), "fp16")
        self.assertEqual(normalize_ane_backend("w8a16"), "w8a16")
        self.assertEqual(normalize_ane_backend("auto"), "w8a16")
        with self.assertRaisesRegex(ValueError, "ane_backend"):
            normalize_ane_backend("invalid")

    def test_ane_backend_requires_mps_device(self):
        key = RuntimeKey(checkpoint="unused", model_device="cpu", ane_backend="w8a16")
        with self.assertRaisesRegex(ValueError, "model_device='mps'"):
            InferenceRuntime.from_key(key)

    def test_precompile_ane_seconds_to_target_buckets_and_list_cache(self):
        self.assertEqual(precompile_ane.seconds_to_target_buckets([5, 10, 15]), (128, 256, 384))
        self.assertEqual(precompile_ane.seconds_to_target_buckets([2.0, 5.0]), (128,))
        with self.assertRaises(ValueError):
            precompile_ane.seconds_to_target_buckets([0.0])
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self.assertEqual(precompile_ane.list_ane_cache(root), [])
            bundle = root / "deadbeef_w8a16" / "dit_b1_s128_c128.mlmodelc"
            bundle.mkdir(parents=True)
            (bundle / "weights.bin").write_bytes(b"12345678")
            entries = precompile_ane.list_ane_cache(root)
            self.assertEqual(entries, [(bundle, 8)])
            self.assertEqual(precompile_ane.main(["--list-cache", "--cache-dir", tmpdir]), 0)

    @unittest.skipUnless(_HAS_MPS, "requires Apple Silicon MPS")
    def test_mps_supports_fp16_and_bf16(self):
        self.assertEqual(list_available_runtime_precisions("mps"), ["fp32", "bf16", "fp16"])
        self.assertIs(
            resolve_runtime_dtype(precision="fp16", device=torch.device("mps")), torch.float16
        )
        self.assertIs(
            resolve_runtime_dtype(precision="bf16", device=torch.device("mps")), torch.bfloat16
        )


@unittest.skipUnless(_HAS_MPS, "requires Apple Silicon MPS")
class MpsVelocityEngineTests(unittest.TestCase):
    def test_fast_conv_transpose1d_parity(self):
        for dtype, atol in ((torch.float32, 1e-4), (torch.float16, 1e-2)):
            for c_in, c_out, t_in, stride in ((64, 32, 11, 12), (32, 16, 17, 10), (16, 8, 23, 2)):
                with self.subTest(dtype=dtype, stride=stride):
                    torch.manual_seed(stride)
                    ref = torch.nn.ConvTranspose1d(
                        c_in, c_out, kernel_size=2 * stride, stride=stride, padding=stride // 2
                    ).to(device="mps", dtype=dtype)
                    fast = MpsFastConvTranspose1d(ref).to(device="mps", dtype=dtype)
                    x = torch.randn(2, c_in, t_in, device="mps", dtype=dtype)
                    with torch.inference_mode():
                        y_ref = ref(x)
                        y_fast = fast(x)
                    self.assertEqual(y_fast.shape, y_ref.shape)
                    torch.testing.assert_close(y_fast, y_ref, atol=atol, rtol=1e-2)

    def test_rf_cfg_parity_with_eager(self):
        for dtype, atol in ((torch.float32, 1e-4), (torch.float16, 2e-2)):
            with self.subTest(dtype=dtype):
                torch.manual_seed(7)
                model = tiny_model(use_duration_predictor=False).eval()
                with torch.no_grad():
                    model.out_proj.weight.normal_(0.0, 0.05)
                    model.out_proj.bias.normal_(0.0, 0.05)
                move_module(model, device=torch.device("mps"), dtype=dtype)
                cond = _make_conditions(model.cfg, torch.device("mps"), dtype)
                untagged = (
                    torch.randn(1, 10, model.cfg.text_dim, device="mps", dtype=dtype),
                    torch.tensor([[True] * 6 + [False] * 4], device="mps"),
                )
                mask = torch.ones(1, 20, device="mps", dtype=torch.bool)
                mask[0, 17:] = False
                guidance = CfgGuidance(
                    scale_text=3.0, scale_speaker=4.0, scale_style=3.0, scale_tag=5.0
                )
                with torch.inference_mode():
                    eager = sample_euler_rf_cfg(
                        model,
                        cond,
                        mask,
                        guidance=guidance,
                        num_steps=6,
                        seed=123,
                        untagged_text=untagged,
                        rf_cuda_graph=False,
                    )
                    engine = MpsVelocityEngine(model)
                    fast = sample_euler_rf_cfg(
                        model,
                        cond,
                        mask,
                        guidance=guidance,
                        num_steps=6,
                        seed=123,
                        untagged_text=untagged,
                        rf_cuda_graph=True,
                        velocity_graphs=engine,
                    )
                self.assertTrue(torch.isfinite(fast).all())
                torch.testing.assert_close(fast, eager, atol=atol, rtol=1e-2)

    def test_rf_cfg_alternating_parity_with_eager(self):
        torch.manual_seed(17)
        model = tiny_model(use_duration_predictor=False).eval()
        with torch.no_grad():
            model.out_proj.weight.normal_(0.0, 0.05)
            model.out_proj.bias.normal_(0.0, 0.05)
        move_module(model, device=torch.device("mps"), dtype=torch.float16)
        cond = _make_conditions(model.cfg, torch.device("mps"), torch.float16)
        untagged = (
            torch.randn(1, 10, model.cfg.text_dim, device="mps", dtype=torch.float16),
            torch.tensor([[True] * 6 + [False] * 4], device="mps"),
        )
        mask = torch.ones(1, 20, device="mps", dtype=torch.bool)
        mask[0, 17:] = False
        guidance = CfgGuidance(scale_text=3.0, scale_speaker=4.0, scale_style=3.0, scale_tag=5.0)
        with torch.inference_mode():
            eager = sample_euler_rf_cfg(
                model,
                cond,
                mask,
                guidance=guidance,
                cfg_guidance_mode="alternating",
                num_steps=8,
                seed=77,
                untagged_text=untagged,
                rf_cuda_graph=False,
            )
            engine = MpsVelocityEngine(model)
            fast = sample_euler_rf_cfg(
                model,
                cond,
                mask,
                guidance=guidance,
                cfg_guidance_mode="alternating",
                num_steps=8,
                seed=77,
                untagged_text=untagged,
                rf_cuda_graph=True,
                velocity_graphs=engine,
            )
        self.assertTrue(torch.isfinite(fast).all())
        torch.testing.assert_close(fast, eager, atol=2e-2, rtol=1e-2)


@unittest.skipUnless(_HAS_ANE, "requires Apple Silicon MPS + coremltools")
class AneVelocityEngineTests(unittest.TestCase):
    def test_ane_and_hybrid_cfg_parity_with_eager(self):
        torch.manual_seed(11)
        model = tiny_model(use_duration_predictor=False).eval()
        with torch.no_grad():
            model.out_proj.weight.normal_(0.0, 0.05)
            model.out_proj.bias.normal_(0.0, 0.05)
        move_module(model, device=torch.device("mps"), dtype=torch.float16)
        cond = _make_conditions(model.cfg, torch.device("mps"), torch.float16)
        untagged = (
            torch.randn(1, 10, model.cfg.text_dim, device="mps", dtype=torch.float16),
            torch.tensor([[True] * 6 + [False] * 4], device="mps"),
        )
        # Non-bucket length S=20 exercises strict padding isolation inside bucket S=128.
        mask = torch.ones(1, 20, device="mps", dtype=torch.bool)
        mask[0, 17:] = False
        guidance = CfgGuidance(scale_text=3.0, scale_speaker=4.0, scale_style=3.0, scale_tag=5.0)

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.dict(os.environ, {"IRODORI_ANE_CACHE": tmpdir, "IRODORI_ANE_HYBRID": "1"}),
        ):
            with torch.inference_mode():
                eager = sample_euler_rf_cfg(
                    model,
                    cond,
                    mask,
                    guidance=guidance,
                    num_steps=6,
                    seed=99,
                    untagged_text=untagged,
                    rf_cuda_graph=False,
                )
                ane = AneVelocityEngine(model, backend="fp16")
                try:
                    # First call compiles and caches .mlmodelc; second call exercises disk cache hit.
                    out1 = sample_euler_rf_cfg(
                        model,
                        cond,
                        mask,
                        guidance=guidance,
                        num_steps=6,
                        seed=99,
                        untagged_text=untagged,
                        rf_cuda_graph=True,
                        velocity_graphs=ane,
                    )
                    ane._compiled.clear()
                    out2 = sample_euler_rf_cfg(
                        model,
                        cond,
                        mask,
                        guidance=guidance,
                        num_steps=6,
                        seed=99,
                        untagged_text=untagged,
                        rf_cuda_graph=True,
                        velocity_graphs=ane,
                    )
                finally:
                    ane.close()

            self.assertTrue(torch.isfinite(out1).all())
            torch.testing.assert_close(out1, out2, atol=1e-4, rtol=1e-4)
            # Every branch mask in spatial-packed B=4 and hybrid tag-drop must match eager closely!
            cos = torch.nn.functional.cosine_similarity(
                eager[:, :17].float().reshape(1, -1), out1[:, :17].float().reshape(1, -1)
            ).item()
            self.assertGreater(cos, 0.999)
            # Masked tail frames get zero velocity, leaving initial noise untouched just like eager.
            torch.testing.assert_close(out1[:, 17:], eager[:, 17:], atol=1e-4, rtol=1e-4)

    def test_ane_pure_branch_mask_isolation_and_alternating(self):
        torch.manual_seed(23)
        model = tiny_model(use_duration_predictor=False).eval()
        with torch.no_grad():
            model.out_proj.weight.normal_(0.0, 0.2)
            model.out_proj.bias.normal_(0.0, 0.1)
            for block in model.blocks:
                for p in block.attention_adaln.parameters():
                    p.normal_(0.0, 0.5)
                for p in block.mlp_adaln.parameters():
                    p.normal_(0.0, 0.5)
        move_module(model, device=torch.device("mps"), dtype=torch.float16)
        cond = _make_conditions(model.cfg, torch.device("mps"), torch.float16)
        mask = torch.ones(1, 20, device="mps", dtype=torch.bool)
        mask[0, 17:] = False
        guidance = CfgGuidance(scale_text=3.0, scale_speaker=4.0, scale_style=3.0)

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.dict(os.environ, {"IRODORI_ANE_CACHE": tmpdir, "IRODORI_ANE_HYBRID": "0"}),
        ):
            ane = AneVelocityEngine(model, backend="fp16")
            try:
                with torch.inference_mode():
                    # Directly verify per-row mask isolation inside packed B=4 with identical x:
                    # guards against CoreML ANE dropping batch>0 slices of attn_mask.
                    packed_cond = Conditions.cat(
                        [cond, cond.drop("text"), cond.drop("speaker"), cond.drop("style")]
                    )
                    packed_mask = mask.repeat(4, 1)
                    times = torch.linspace(0.999, 0.0, 5, device="mps")
                    mods_ane = ane.modulations(times, (4, "linear", -1.0))
                    mods_mps = ane.mps.modulations(times, (4, "linear", -1.0))
                    phase_ane = ane.bind(packed_cond, packed_mask, shared_rows=1, tag_rows=0)
                    phase_mps = ane.mps.bind(packed_cond, packed_mask, shared_rows=1, tag_rows=0)
                    x0 = torch.randn(1, 20, model.cfg.latent_dim, device="mps", dtype=torch.float16)
                    v_ane = phase_ane(x0.expand(4, -1, -1), mods_ane[0])
                    v_mps = phase_mps(x0.expand(4, -1, -1), mods_mps[0])
                    for row in range(1, 4):
                        d_ane = (v_ane[row, :17] - v_ane[0, :17]).float().reshape(1, -1)
                        d_mps = (v_mps[row, :17] - v_mps[0, :17]).float().reshape(1, -1)
                        self.assertGreater(d_ane.abs().max().item(), 1e-3)
                        cos_d = torch.nn.functional.cosine_similarity(d_ane, d_mps).item()
                        self.assertGreater(cos_d, 0.95)

                    # Also verify alternating CFG parity on pure ANE.
                    eager_alt = sample_euler_rf_cfg(
                        model,
                        cond,
                        mask,
                        guidance=guidance,
                        cfg_guidance_mode="alternating",
                        num_steps=8,
                        seed=55,
                        rf_cuda_graph=False,
                    )
                    ane_alt = sample_euler_rf_cfg(
                        model,
                        cond,
                        mask,
                        guidance=guidance,
                        cfg_guidance_mode="alternating",
                        num_steps=8,
                        seed=55,
                        rf_cuda_graph=True,
                        velocity_graphs=ane,
                    )
                cos_alt = torch.nn.functional.cosine_similarity(
                    eager_alt[:, :17].float().reshape(1, -1),
                    ane_alt[:, :17].float().reshape(1, -1),
                ).item()
                self.assertGreater(cos_alt, 0.999)
            finally:
                ane.close()
