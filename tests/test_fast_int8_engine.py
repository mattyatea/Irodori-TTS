"""Tests for FP32 DACVAE optimization, fused SilentCipher encoder, and FastInt8RFEngine helpers."""

from __future__ import annotations

import io
import unittest
import wave
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from irodori_tts.codec import optimize_fp32_dacvae_decoder
from irodori_tts.duration_units import (
    BRACKET_CLOSE_FIRST,
    BRACKET_INSIDE_AFTER,
    BRACKET_OPEN,
    BRACKET_SELF_CLOSED,
    build_duration_token_layout,
)
from irodori_tts.fast_int8_engine import (
    _build_duration_layout_cpu,
    _eval_cfg_step,
    _quantize_weight_i8,
    encode_pcm_or_wav,
)
from irodori_tts.guidance import CfgGuidance
from irodori_tts.inference_runtime import InferenceRuntime, SamplingRequest
from irodori_tts.watermark import (
    IRODORI_WATERMARK_PAYLOAD,
    FusedSilentCipherEncoder,
    SilentCipherWatermarker,
    _FusedSCLayer,
)

try:
    from dacvae import DACVAE
except ImportError:  # pragma: no cover
    DACVAE = None


class _FakeSCLayer(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.gate = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        with torch.no_grad():
            self.bn.running_mean.normal_(0.0, 0.2)
            self.bn.running_var.uniform_(0.5, 2.0)
            self.bn.weight.uniform_(0.5, 1.5)
            self.bn.bias.normal_(0.0, 0.1)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x) * torch.sigmoid(self.gate(x)))


class _FakeSilentCipherModel:
    """Minimal pure-PyTorch SilentCipher mock matching encode_wav math for parity testing."""

    def __init__(self, *, sr: int = 8000, n_fft: int = 128, hop: int = 32, band: int = 32) -> None:
        torch.manual_seed(7)
        self.device = torch.device("cpu")
        self.sr = sr
        self.average_energy_VCTK = 0.01
        self.config = SimpleNamespace(
            message_band_size=band,
            ensure_negative_message=False,
            ensure_constrained_message=True,
            frame_level_normalization=True,
            utterance_level_normalization=False,
            message_sdr=30.0,
            message_len=20,
        )
        self.stft = SimpleNamespace(
            filter_length=n_fft,
            hop_len=hop,
            window=torch.hann_window(n_fft),
        )
        self.enc_c = nn.Module()
        self.enc_c.main = nn.ModuleList([_FakeSCLayer(1, 32), _FakeSCLayer(32, 32)])
        self.enc_c.msg_proj = nn.Linear(4, n_fft // 2 + 1)
        self.enc_c.transform_message = self._transform_message

        self.dec_c = nn.Module()
        self.dec_c.main = nn.ModuleList([_FakeSCLayer(96, 16), _FakeSCLayer(16, 1)])

    def letters_encoding(self, frames: int, messages: list[list[int]]):
        # Deterministic repeating 4-feature matrix per frame, period=4.
        m = messages[0]
        pat = torch.tensor(
            [[(m[(i + j) % len(m)] + 1.0) / 5.0 for j in range(4)] for i in range(frames)],
            dtype=torch.float32,
        )
        return pat.numpy(), None

    def _transform_message(self, msg: torch.Tensor) -> torch.Tensor:
        # msg: (1, T, 4) -> (1, 1, F, T)
        return self.enc_c.msg_proj(msg).transpose(1, 2).unsqueeze(1)

    @torch.no_grad()
    def reference_encode(self, y: torch.Tensor, payload: tuple[int, ...]) -> torch.Tensor:
        orig_power = torch.mean(y * y)
        scale_in = torch.sqrt(torch.tensor(self.average_energy_VCTK) / orig_power)
        y_scaled = y * scale_in
        n_fft, hop, win = self.stft.filter_length, self.stft.hop_len, self.stft.window
        pad = n_fft - (y_scaled.shape[0] % n_fft)
        y_pad = F.pad(y_scaled.unsqueeze(0), (0, pad))
        fft = torch.stft(y_pad, n_fft, hop, n_fft, window=win, return_complex=True)
        mag = fft.abs()
        carrier = mag[:, None, :, :]

        bitstring = "".join(f"{b:08b}" for b in payload)
        four_bit = [int(bitstring[i * 2 : i * 2 + 2], 2) for i in range(len(bitstring) // 2)]
        msgs, _ = self.letters_encoding(int(carrier.shape[3]), [four_bit])
        msg_enc = self._transform_message(torch.tensor(msgs, dtype=torch.float32).unsqueeze(0))

        car_enc = carrier
        for layer in self.enc_c.main:
            car_enc = layer(car_enc)
        merged = torch.cat(
            (car_enc, carrier.repeat(1, 32, 1, 1), msg_enc.repeat(1, 32, 1, 1)), dim=1
        )
        h = merged
        for layer in self.dec_c.main:
            h = layer(h)
        band = self.config.message_band_size
        full_f = n_fft // 2 + 1
        h = h[:, :, :band, :]
        h_rms = torch.sqrt((h * h).sum(dim=2, keepdim=True) / float(full_f))
        sdr_div = 10.0 ** (self.config.message_sdr / 20.0)
        msg_info = h / h_rms.clamp_min(1e-12) / sdr_div
        msg_info = msg_info * torch.sqrt((carrier * carrier).mean(dim=2, keepdim=True))

        mag_band = mag[:, :band, :]
        delta = msg_info.squeeze(1).clamp(-mag_band, mag_band)
        mag_new = mag.clone()
        mag_new[:, :band, :] = mag_band + delta
        scale_mag = torch.where(mag > 1e-12, mag_new / mag.clamp_min(1e-12), torch.zeros_like(mag))
        y_rec = torch.istft(fft * scale_mag, n_fft, hop_length=hop, win_length=n_fft, window=win)
        return y_rec[:, :-pad] / scale_in


class FusedSilentCipherTests(unittest.TestCase):
    def test_fused_sc_layer_matches_original_and_34ch_fold(self):
        torch.manual_seed(0)
        layer = _FakeSCLayer(96, 16)
        fused = _FusedSCLayer(layer, fold_34ch=True)

        car_enc = torch.randn(1, 32, 20, 12)
        carrier = torch.randn(1, 1, 20, 12)
        msg = torch.randn(1, 1, 20, 12)

        orig_in = torch.cat((car_enc, carrier.repeat(1, 32, 1, 1), msg.repeat(1, 32, 1, 1)), dim=1)
        fused_in = torch.cat((car_enc, carrier, msg), dim=1)

        with torch.no_grad():
            expected = layer(orig_in)
            actual = fused(fused_in)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_fused_encoder_matches_reference_silentcipher(self):
        wm = _FakeSilentCipherModel()
        fused = FusedSilentCipherEncoder(wm, device="cpu")
        torch.manual_seed(42)
        wav = torch.randn(4000) * 0.2

        expected = wm.reference_encode(wav, IRODORI_WATERMARK_PAYLOAD)
        actual = fused.encode_block(
            wav, src_sr=wm.sr, dst_sr=wm.sr, payload=IRODORI_WATERMARK_PAYLOAD
        )
        self.assertEqual(actual.shape, expected.shape)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_fused_encoder_handles_silence_and_resampling(self):
        wm = _FakeSilentCipherModel(sr=8000)
        fused = FusedSilentCipherEncoder(wm, device="cpu")
        silence = torch.zeros(4000)
        out = fused.encode_block(silence, src_sr=8000, dst_sr=4000)
        self.assertEqual(out.shape, (1, 2000))
        self.assertTrue((out == 0).all())

    def test_watermarker_drop_backend_model_keeps_ready_with_fused(self):
        wm = _FakeSilentCipherModel()
        marker = object.__new__(SilentCipherWatermarker)
        marker.model = wm
        marker._fused = FusedSilentCipherEncoder(wm, device="cpu")
        marker.drop_backend_model()
        self.assertIsNone(marker.model)
        self.assertTrue(marker.ready)
        out = marker.encode_one(torch.randn(1, 16000) * 0.1, sample_rate=8000)
        self.assertEqual(out.shape, (1, 16000))


class DurationLayoutCpuParityTests(unittest.TestCase):
    def test_cpu_layout_matches_tensor_implementation(self):
        vocab_size = 30
        bracket_codes = torch.zeros(vocab_size, dtype=torch.long)
        bracket_codes[2] = BRACKET_OPEN | BRACKET_INSIDE_AFTER  # "["
        bracket_codes[3] = BRACKET_CLOSE_FIRST  # "]"
        bracket_codes[4] = BRACKET_OPEN | BRACKET_SELF_CLOSED  # "[tag]"
        scope_open = torch.tensor([10, 12], dtype=torch.long)
        scope_close = torch.tensor([11, 13], dtype=torch.long)
        bracket_list = bracket_codes.tolist()
        open_map = {10: 0, 12: 1}
        close_map = {11: 0, 13: 1}

        sequences = [
            [1, 5, 6, 7],  # plain
            [1, 2, 5, 6, 3, 7, 4, 8],  # multi-token + self-closed brackets
            [1, 2, 5, 6],  # unclosed bracket
            [1, 10, 5, 12, 6, 13, 7, 11, 8],  # nested scopes
            [1, 10, 2, 5, 3, 6, 11, 13],  # scope + bracket + stray close
        ]
        for seq in sequences:
            with self.subTest(seq=seq):
                ids = torch.tensor([seq], dtype=torch.long)
                mask = torch.ones_like(ids, dtype=torch.bool)
                expected = build_duration_token_layout(
                    ids,
                    mask,
                    bracket_codes=bracket_codes,
                    scope_open_ids=scope_open,
                    scope_close_ids=scope_close,
                )
                actual = _build_duration_layout_cpu(
                    seq, bracket_list, open_map, close_map, 2, torch.device("cpu")
                )
                self.assertTrue(torch.equal(actual.silent, expected.silent))
                self.assertTrue(torch.equal(actual.unit, expected.unit))
                self.assertTrue(torch.equal(actual.scope_source, expected.scope_source))


class QuantizeAndEncodeTests(unittest.TestCase):
    def test_quantize_weight_i8_shape_and_accuracy(self):
        torch.manual_seed(1)
        w = torch.randn(64, 32)
        w_i8_t, w_scale = _quantize_weight_i8(w)
        self.assertEqual(w_i8_t.shape, (32, 64))
        self.assertEqual(w_i8_t.dtype, torch.int8)
        self.assertTrue(w_i8_t.is_contiguous())
        self.assertEqual(w_scale.shape, (1, 64))
        recon = (w_i8_t.float() * w_scale).t()
        self.assertLess((w - recon).abs().max().item(), 0.04)

    def test_encode_pcm_or_wav_roundtrip_and_non_finite_guard(self):
        wav = torch.tensor([[0.0, 0.5, -0.5, 1.5, -2.0]], dtype=torch.float32)
        pcm = encode_pcm_or_wav(wav, "pcm", sample_rate=24000)
        self.assertEqual(len(pcm), 5 * 2)

        wav_bytes = encode_pcm_or_wav(wav, "wav", sample_rate=24000)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnframes(), 5)
            self.assertEqual(wf.readframes(5), pcm)

        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            encode_pcm_or_wav(torch.tensor([0.0, float("nan")]), "pcm", sample_rate=24000)


class CfgStepDispatchTests(unittest.TestCase):
    def test_eval_cfg_step_alternating_and_independent(self):
        guidance = CfgGuidance(
            scale_text=3.0,
            scale_voice=2.0,
            scale_style=1.5,
            scale_tag=5.0,
            min_t=0.5,
            max_t=1.0,
            min_t_voice=0.7,
            min_t_style=0.7,
            min_t_tag=0.7,
        )
        times = [0.95, 0.85, 0.75, 0.60, 0.30]
        vals = {
            "cond": torch.tensor([[[10.0]]]),
            "text": torch.tensor([[[6.0]]]),
            "voice": torch.tensor([[[8.0]]]),
            "style": torch.tensor([[[7.0]]]),
            "tag": torch.tensor([[[9.0]]]),
        }
        seen: list[tuple[str, ...]] = []

        def fake_run(branches: tuple[str, ...]) -> torch.Tensor:
            seen.append(branches)
            return torch.cat([vals[b] for b in branches], dim=0)

        # Step 0 (t=0.95): independent packs all 4 active branches + cond.
        v_ind = _eval_cfg_step(
            0,
            times,
            guidance,
            cfg_guidance_mode="independent",
            has_tag=True,
            has_voice=True,
            has_style=True,
            run_branches=fake_run,
        )
        self.assertEqual(seen[-1], ("cond", "text", "voice", "style", "tag"))
        # 10 + 3*(10-6) + 2*(10-8) + 1.5*(10-7) + (5-3)*(10-9) = 10 + 12 + 4 + 4.5 + 2 = 32.5
        self.assertAlmostEqual(float(v_ind.item()), 32.5, places=5)

        # Alternating steps 0, 1, 2 rotate text(+tag), voice, style.
        seen.clear()
        v0 = _eval_cfg_step(
            0,
            times,
            guidance,
            cfg_guidance_mode="alternating",
            has_tag=True,
            has_voice=True,
            has_style=True,
            run_branches=fake_run,
        )
        v1 = _eval_cfg_step(
            1,
            times,
            guidance,
            cfg_guidance_mode="alternating",
            has_tag=True,
            has_voice=True,
            has_style=True,
            run_branches=fake_run,
        )
        v2 = _eval_cfg_step(
            2,
            times,
            guidance,
            cfg_guidance_mode="alternating",
            has_tag=True,
            has_voice=True,
            has_style=True,
            run_branches=fake_run,
        )
        v4 = _eval_cfg_step(
            4,
            times,
            guidance,
            cfg_guidance_mode="alternating",
            has_tag=True,
            has_voice=True,
            has_style=True,
            run_branches=fake_run,
        )
        self.assertEqual(
            seen,
            [("cond", "text", "tag"), ("cond", "voice"), ("cond", "style"), ("cond",)],
        )
        self.assertAlmostEqual(float(v0.item()), 10.0 + 3.0 * 4.0 + 2.0 * 1.0, places=5)
        self.assertAlmostEqual(float(v1.item()), 10.0 + 2.0 * 2.0, places=5)
        self.assertAlmostEqual(float(v2.item()), 10.0 + 1.5 * 3.0, places=5)
        self.assertAlmostEqual(float(v4.item()), 10.0, places=5)


@unittest.skipIf(DACVAE is None, "dacvae is not installed")
class OptimizeFP32DACVAETests(unittest.TestCase):
    def test_optimize_fp32_dacvae_decoder_preserves_output(self):
        kwargs = {
            "encoder_dim": 4,
            "encoder_rates": [2, 4],
            "latent_dim": 16,
            "decoder_dim": 16,
            "decoder_rates": [4, 2],
            "n_codebooks": 2,
            "codebook_size": 8,
            "codebook_dim": 8,
            "sample_rate": 800,
        }
        torch.manual_seed(0)
        model = DACVAE(**kwargs).eval()
        if hasattr(model.decoder, "alpha"):
            model.decoder.alpha = 0.0
            if hasattr(model.decoder, "wm_model"):
                model.decoder.watermark = (
                    lambda x, message=None, _d=model.decoder: _d.wm_model.encoder_block.forward_no_conv(
                        x
                    )
                )
        z = torch.randn(1, 8, 12)
        with torch.inference_mode():
            expected = model.decode(z)

        optimized = optimize_fp32_dacvae_decoder(
            model, prune_encoder=True, disable_slow_sm75_cudnn=False
        )
        self.assertTrue(optimized)
        self.assertIsNone(model.encoder)
        with torch.inference_mode():
            actual = model.decode(z)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


class DecodePreTrimHaloTests(unittest.TestCase):
    def test_decode_candidates_pretrims_flat_tail_with_halo(self):
        runtime = object.__new__(InferenceRuntime)
        runtime.codec = SimpleNamespace(decode_hop_length=2, model=SimpleNamespace(decoder=None))
        seen_frames: list[int] = []

        def fake_decode(_plan, latents):
            seen_frames.append(int(latents.shape[1]))
            return latents[:, :, :1].transpose(1, 2).repeat_interleave(2, -1)

        runtime._decode = fake_decode

        # 30 frames total; flat zero tail starts at frame 5 -> keep=10 samples, decode=5+8=13 frames.
        latents = torch.ones(1, 30, 4)
        latents[:, 5:, :] = 0.0
        plan = SimpleNamespace(
            req=SamplingRequest(text="hello", trim_tail=True, tail_window_size=4),
            target_samples=60,
            decode_mode="sequential",
            history_latent=torch.empty(0, 4),
        )
        out = runtime._decode_candidates(plan, latents)
        self.assertEqual(seen_frames, [13])
        self.assertEqual(out[0].shape, (1, 10))
        self.assertTrue((out[0] == 1.0).all())


if __name__ == "__main__":
    unittest.main()
