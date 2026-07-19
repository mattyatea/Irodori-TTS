from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from irodori_tts.inference_runtime import RuntimeKey
from irodori_tts.watermark import SilentCipherWatermarker


class _Backend:
    def __init__(self, device: str, *, fail_with_oom: bool = False) -> None:
        self.device = torch.device(device)
        self.fail_with_oom = fail_with_oom

    def encode_wav(self, audio, sample_rate, payload, *, calc_sdr):
        if self.fail_with_oom:
            raise torch.cuda.OutOfMemoryError("test CUDA OOM")
        return audio + 1.0, None


class SilentCipherWatermarkerTests(unittest.TestCase):
    def test_runtime_key_defaults_watermark_device_to_codec_compatibility_mode(self) -> None:
        key = RuntimeKey(checkpoint="model.safetensors", model_device="cpu")

        self.assertIsNone(key.watermark_device)

    def test_runtime_key_preserves_existing_positional_argument_order(self) -> None:
        key = RuntimeKey(
            "model.safetensors",
            "cuda",
            "codec/repo",
            "bf16",
            "cuda",
            "fp32",
            False,
            False,
            True,
            True,
        )

        self.assertEqual(key.codec_precision, "fp32")
        self.assertTrue(key.compile_dynamic)
        self.assertIsNone(key.watermark_device)

    def test_cuda_oom_releases_backend_and_retries_once_on_cpu(self) -> None:
        load_calls: list[str] = []

        def load_backend(*, device: str, model_type: str):
            load_calls.append(device)
            return _Backend(device, fail_with_oom=device.startswith("cuda"))

        with (
            patch.object(SilentCipherWatermarker, "_load_backend", side_effect=load_backend),
            patch("irodori_tts.watermark.gc.collect") as collect,
            patch("irodori_tts.watermark.torch.cuda.empty_cache") as empty_cache,
        ):
            watermarker = SilentCipherWatermarker(device="cuda")
            with patch.object(
                watermarker,
                "encode_one",
                side_effect=[torch.cuda.OutOfMemoryError("test CUDA OOM"), torch.ones(4)],
            ):
                encoded = watermarker.encode_batch([torch.zeros(4)], sample_rate=48_000)

        self.assertEqual(load_calls, ["cuda", "cpu"])
        self.assertEqual(watermarker.device, torch.device("cpu"))
        self.assertTrue(torch.equal(encoded[0], torch.ones(4)))
        collect.assert_called_once_with()
        empty_cache.assert_called_once_with()

    def test_cpu_oom_is_not_retried(self) -> None:
        backend = _Backend("cpu", fail_with_oom=True)
        with patch.object(SilentCipherWatermarker, "_load_backend", return_value=backend):
            watermarker = SilentCipherWatermarker(device="cpu")
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                watermarker.encode_batch([torch.zeros(4)], sample_rate=48_000)

    def test_cuda_oom_does_not_return_unwatermarked_audio_when_cpu_load_fails(self) -> None:
        with (
            patch.object(
                SilentCipherWatermarker,
                "_load_backend",
                side_effect=[_Backend("cuda"), None],
            ),
            patch("irodori_tts.watermark.gc.collect"),
            patch("irodori_tts.watermark.torch.cuda.empty_cache"),
        ):
            watermarker = SilentCipherWatermarker(device="cuda")
            with (
                patch.object(
                    watermarker,
                    "encode_one",
                    side_effect=torch.cuda.OutOfMemoryError("test CUDA OOM"),
                ),
                self.assertRaisesRegex(RuntimeError, "Audio was not returned without a watermark"),
            ):
                watermarker.encode_batch([torch.zeros(4)], sample_rate=48_000)


if __name__ == "__main__":
    unittest.main()
