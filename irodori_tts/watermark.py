"""Inaudible SilentCipher watermark on generated audio. It is optional: without the
``silentcipher`` package or its model, audio is returned unmarked."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

logger = logging.getLogger(__name__)

IRODORI_WATERMARK_PAYLOAD = (73, 82, 68, 84, 83)  # "IRDTS"


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _as_single_channel_vector(audio: torch.Tensor) -> torch.Tensor | None:
    squeezed = audio.detach().float().squeeze()
    if squeezed.ndim == 0 or squeezed.numel() == 0:
        return None
    if squeezed.ndim == 1:
        return squeezed
    return squeezed.reshape(-1)


def _match_original_rank(audio: torch.Tensor, *, reference: torch.Tensor) -> torch.Tensor:
    if reference.ndim == 2:
        return audio.reshape(1, -1)
    return audio.reshape(-1)


def _can_fuse_silentcipher(wm_model: object) -> bool:
    """Return True when ``wm_model`` exposes the SilentCipher encoder modules we can fuse."""
    required = ("enc_c", "dec_c", "stft", "config", "sr", "letters_encoding", "average_energy_VCTK")
    if not all(hasattr(wm_model, attr) for attr in required):
        return False
    enc_c = getattr(wm_model, "enc_c", None)
    dec_c = getattr(wm_model, "dec_c", None)
    return (
        hasattr(enc_c, "main")
        and hasattr(enc_c, "transform_message")
        and hasattr(dec_c, "main")
        and len(enc_c.main) > 0
        and len(dec_c.main) > 0
    )


class _FusedSCLayer(nn.Module):
    """Fuses SilentCipher's gated Conv2d + eval BatchNorm2d (and optional 96->34ch folding)."""

    def __init__(self, orig_layer: nn.Module, *, fold_34ch: bool = False) -> None:
        super().__init__()
        c_w = orig_layer.conv.weight.detach()
        c_b = orig_layer.conv.bias.detach()
        g_w = orig_layer.gate.weight.detach()
        g_b = orig_layer.gate.bias.detach()
        if fold_34ch and int(c_w.shape[1]) == 96:
            # Original input concatenated [carrier_enc(32), carrier.repeat(32), msg_enc.repeat(32)].
            # Summing weights across each repeated 32-channel block is mathematically identical.
            def _fold(w: torch.Tensor) -> torch.Tensor:
                return torch.cat(
                    [
                        w[:, :32],
                        w[:, 32:64].sum(dim=1, keepdim=True),
                        w[:, 64:96].sum(dim=1, keepdim=True),
                    ],
                    dim=1,
                )

            c_w = _fold(c_w)
            g_w = _fold(g_w)

        dim_in, dim_out = int(c_w.shape[1]), int(c_w.shape[0])
        self.conv_gate = nn.Conv2d(
            dim_in,
            dim_out * 2,
            kernel_size=orig_layer.conv.kernel_size,
            stride=orig_layer.conv.stride,
            padding=orig_layer.conv.padding,
            bias=True,
        ).to(device=c_w.device, dtype=c_w.dtype)
        with torch.no_grad():
            self.conv_gate.weight[:dim_out].copy_(c_w)
            self.conv_gate.weight[dim_out:].copy_(g_w)
            self.conv_gate.bias[:dim_out].copy_(c_b)
            self.conv_gate.bias[dim_out:].copy_(g_b)
        self.dim_out = dim_out

        bn = orig_layer.bn
        inv_std = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
        self.register_buffer("bn_scale", inv_std.view(1, -1, 1, 1))
        self.register_buffer(
            "bn_bias",
            (bn.bias.detach() - bn.running_mean.detach() * inv_std).view(1, -1, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, g = self.conv_gate(x).split(self.dim_out, dim=1)
        return (c * torch.sigmoid(g)) * self.bn_scale + self.bn_bias


class FusedSilentCipherEncoder(nn.Module):
    """Fused SilentCipher encoder for low-latency watermarking on CUDA and MPS GPUs.

    Preserves the SilentCipher algorithm while eliminating redundant channel repeats,
    unfused BatchNorm/gate ops, out-of-band frequency convolutions, and per-call resampler
    filter reconstruction.
    """

    def __init__(self, wm_model, *, device: torch.device | str | None = None) -> None:
        super().__init__()
        target_device = torch.device(wm_model.device if device is None else device)
        self.device = target_device
        self.sr = int(wm_model.sr)
        self.enc_layers = nn.Sequential(*[_FusedSCLayer(layer) for layer in wm_model.enc_c.main])
        self._folded_first_dec = int(wm_model.dec_c.main[0].conv.weight.shape[1]) == 96
        self.dec_layers = nn.Sequential(
            *[
                _FusedSCLayer(layer, fold_34ch=(idx == 0 and self._folded_first_dec))
                for idx, layer in enumerate(wm_model.dec_c.main)
            ]
        )

        self.register_buffer(
            "win", wm_model.stft.window.detach().to(device=target_device, dtype=torch.float32)
        )
        self.n_fft = int(wm_model.stft.filter_length)
        self.hop = int(wm_model.stft.hop_len)
        self.band = int(wm_model.config.message_band_size)
        self.full_f = self.n_fft // 2 + 1
        # Exact vertical receptive field of the 2D conv stack above message_band_size.
        extra_bins = sum(
            int(layer.conv.kernel_size[0]) // 2 for layer in wm_model.enc_c.main
        ) + sum(int(layer.conv.kernel_size[0]) // 2 for layer in wm_model.dec_c.main)
        self.freq_bins = min(self.full_f, self.band + extra_bins)
        self.ensure_neg = bool(wm_model.config.ensure_negative_message)
        self.ensure_constrained = bool(wm_model.config.ensure_constrained_message)
        self.frame_norm = bool(wm_model.config.frame_level_normalization)
        self.utt_norm = bool(wm_model.config.utterance_level_normalization)
        self.sdr_div = 10.0 ** (float(wm_model.config.message_sdr) / 20.0)
        self.avg_energy = float(wm_model.average_energy_VCTK)
        self._message_len = int(wm_model.config.message_len)
        self._letters_encoding = wm_model.letters_encoding
        self._transform_message = wm_model.enc_c.transform_message
        self._resamplers: dict[tuple[int, int], torchaudio.transforms.Resample] = {}
        self._msg_templates: dict[tuple[int, ...], torch.Tensor] = {}

        self.to(target_device)
        # Precompute the default Irodori payload template once at startup.
        self._get_message_template(IRODORI_WATERMARK_PAYLOAD)

    def _get_resampler(self, src_sr: int, dst_sr: int) -> torchaudio.transforms.Resample | None:
        if src_sr == dst_sr:
            return None
        key = (int(src_sr), int(dst_sr))
        resampler = self._resamplers.get(key)
        if resampler is None:
            resampler = torchaudio.transforms.Resample(key[0], key[1]).to(self.device)
            self._resamplers[key] = resampler
        return resampler

    def _get_message_template(self, payload: tuple[int, ...]) -> torch.Tensor:
        tmpl = self._msg_templates.get(payload)
        if tmpl is not None:
            return tmpl
        bitstring = "".join(f"{byte:08b}" for byte in payload)
        four_bit = [int(bitstring[i * 2 : i * 2 + 2], 2) for i in range(len(bitstring) // 2)]
        msgs_1, _ = self._letters_encoding(self._message_len, [four_bit])
        msg_1 = torch.tensor(msgs_1, device=self.device, dtype=torch.float32).unsqueeze(0)
        with torch.inference_mode():
            tmpl = self._transform_message(msg_1)[:, :, : self.freq_bins, :].contiguous()
        self._msg_templates[payload] = tmpl
        return tmpl

    @torch.inference_mode()
    def encode_block(
        self,
        block: torch.Tensor,
        *,
        src_sr: int,
        dst_sr: int,
        payload: tuple[int, ...] = IRODORI_WATERMARK_PAYLOAD,
    ) -> torch.Tensor:
        """Watermark a single 1D float32 block on ``self.device`` and return ``(1, samples_dst)``."""
        wav = block.to(device=self.device, dtype=torch.float32).reshape(1, -1)
        res_in = self._get_resampler(src_sr, self.sr)
        res_out = self._get_resampler(self.sr, dst_sr)
        y = res_in(wav).squeeze(0) if res_in is not None else wav.squeeze(0)
        orig_power = torch.mean(y * y)
        if float(orig_power.item()) == 0.0:
            y_out = y.unsqueeze(0)
            return res_out(y_out) if res_out is not None else y_out

        scale_in = torch.sqrt(self.avg_energy / orig_power)
        y_scaled = y * scale_in
        num_samples = int(y_scaled.shape[0])
        pad = self.n_fft - (num_samples % self.n_fft)
        y_pad = F.pad(y_scaled.unsqueeze(0), (0, pad))
        fft = torch.stft(
            y_pad, self.n_fft, self.hop, self.n_fft, window=self.win, return_complex=True
        )
        mag = fft.abs()
        carrier = mag[:, None, :, :]
        carrier_sub = carrier[:, :, : self.freq_bins, :]

        t_frames = int(carrier.shape[3])
        msg_template = self._get_message_template(payload)
        period = int(msg_template.shape[3])
        reps = (t_frames + period - 1) // period
        msg_enc = msg_template.repeat(1, 1, 1, reps)[:, :, :, :t_frames]

        car_enc = self.enc_layers(carrier_sub)
        if self._folded_first_dec:
            merged = torch.cat((car_enc, carrier_sub, msg_enc), dim=1)
        else:
            merged = torch.cat(
                (car_enc, carrier_sub.repeat(1, 32, 1, 1), msg_enc.repeat(1, 32, 1, 1)), dim=1
            )
        h = self.dec_layers(merged)
        if self.ensure_neg:
            h = h.abs()
        h = h[:, :, : self.band, :]
        h_rms = torch.sqrt((h * h).sum(dim=2, keepdim=True) / float(self.full_f))
        msg_info = h / h_rms.clamp_min(1e-12) / self.sdr_div
        if self.frame_norm:
            msg_info = msg_info * torch.sqrt((carrier * carrier).mean(dim=2, keepdim=True))
        elif self.utt_norm:
            msg_info = msg_info * torch.sqrt((carrier * carrier).mean(dim=(2, 3), keepdim=True))

        mag_band = mag[:, : self.band, :]
        delta = msg_info.squeeze(1)
        mag_new = mag.clone()
        if self.ensure_neg:
            mag_new[:, : self.band, :] = F.relu(mag_band - delta)
        elif self.ensure_constrained:
            delta = delta.clamp(-mag_band, mag_band)
            mag_new[:, : self.band, :] = mag_band + delta
        else:
            mag_new[:, : self.band, :] = (mag_band + delta).abs()

        scale_mag = torch.where(mag > 1e-12, mag_new / mag.clamp_min(1e-12), torch.zeros_like(mag))
        y_rec = torch.istft(
            fft * scale_mag,
            self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.win,
        )
        y_rec = y_rec[:, :-pad] / scale_in
        return res_out(y_rec) if res_out is not None else y_rec


class SilentCipherWatermarker:
    """Embeds the Irodori-TTS payload into audio. ``ready`` is False when the backend
    could not be loaded; encoding then returns its input unchanged."""

    def __init__(
        self,
        *,
        device: str,
        model_type: str = "44.1k",
        fast_gpu: bool | None = None,
        drop_decoder: bool = False,
    ) -> None:
        self.model = self._load_backend(device=device, model_type=model_type)
        self._fused: FusedSilentCipherEncoder | None = None
        if self.model is not None:
            use_fast = (
                _env_flag("IRODORI_FAST_WATERMARK", True) if fast_gpu is None else bool(fast_gpu)
            )
            backend_device = str(getattr(self.model, "device", device))
            if (
                use_fast
                and backend_device.startswith(("cuda", "mps"))
                and _can_fuse_silentcipher(self.model)
            ):
                self._fused = FusedSilentCipherEncoder(self.model, device=backend_device)
                if drop_decoder:
                    # Free the unused SilentCipher decoder/duplicate weights on GPU.
                    self.model = None

    @staticmethod
    def _load_backend(*, device: str, model_type: str):
        try:
            import silentcipher
        except ImportError:
            logger.warning(
                "SilentCipher package is unavailable; generated audio will not be watermarked."
            )
            return None

        try:
            return silentcipher.get_model(model_type=model_type, device=device)
        except Exception as exc:
            logger.warning(
                "SilentCipher model could not be loaded (%s); generated audio will not be "
                "watermarked.",
                exc,
            )
            return None

    @property
    def ready(self) -> bool:
        return self._fused is not None or self.model is not None

    def drop_backend_model(self) -> None:
        """Drop the unfused SilentCipher backend once the fused encoder holds its weights."""
        if self._fused is not None:
            self.model = None

    @torch.inference_mode()
    def encode_one_gpu(
        self,
        audio: torch.Tensor,
        *,
        sample_rate: int,
        dst_sample_rate: int | None = None,
        payload: Iterable[int] = IRODORI_WATERMARK_PAYLOAD,
    ) -> torch.Tensor:
        """Watermark ``audio`` and return ``(1, samples_out)`` on the watermarker device.

        When ``dst_sample_rate`` differs from ``sample_rate`` and the fused encoder is active,
        resampling goes directly ``sample_rate -> 44.1 kHz -> dst_sample_rate`` on GPU.
        """
        out_sr = int(sample_rate if dst_sample_rate is None else dst_sample_rate)
        vector = _as_single_channel_vector(audio)
        if vector is None:
            return audio

        if self._fused is None:
            marked = self.encode_one(audio, sample_rate=sample_rate, payload=payload)
            marked_2d = marked.reshape(1, -1)
            if out_sr != sample_rate:
                marked_2d = torchaudio.functional.resample(marked_2d, sample_rate, out_sr)
            return marked_2d.to(audio.device)

        # Fourteen messages of 21 hops each keep the 44.1 kHz watermark in phase
        # at both codec rates (327680 samples at 24 kHz, twice that at 48 kHz).
        block_size = 14 * 21 * 2048 * sample_rate // 44100
        min_samples = 2 * sample_rate
        payload_tuple = tuple(int(b) for b in payload)
        blocks = []
        for block in vector.split(block_size):
            samples = int(block.numel())
            out_samples = (
                samples
                if out_sr == sample_rate
                else max(1, (samples * out_sr + sample_rate // 2) // sample_rate)
            )
            if samples < min_samples:
                block = F.pad(block, (0, min_samples - samples))
            encoded = self._fused.encode_block(
                block, src_sr=sample_rate, dst_sr=out_sr, payload=payload_tuple
            )
            blocks.append(encoded[:, :out_samples])
        return blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=1)

    def encode_one(
        self,
        audio: torch.Tensor,
        *,
        sample_rate: int,
        payload: Iterable[int] = IRODORI_WATERMARK_PAYLOAD,
    ) -> torch.Tensor:
        if not self.ready:
            return audio

        vector = _as_single_channel_vector(audio)
        if vector is None:
            return audio

        if self._fused is not None:
            encoded = self.encode_one_gpu(
                vector,
                sample_rate=sample_rate,
                dst_sample_rate=sample_rate,
                payload=payload,
            )
            return _match_original_rank(
                encoded.to(dtype=torch.float32, device="cpu"), reference=audio
            )

        # Fourteen messages of 21 hops each keep the 44.1 kHz watermark in phase
        # at both codec rates (327680 samples at 24 kHz, twice that at 48 kHz).
        block_size = 14 * 21 * 2048 * sample_rate // 44100
        message = list(payload)
        blocks = []
        for block in vector.split(block_size):
            samples = block.numel()
            if samples < 2 * sample_rate:
                block = torch.nn.functional.pad(block, (0, 2 * sample_rate - samples))
            encoded, _ = self.model.encode_wav(
                block.to(self.model.device), sample_rate, message, calc_sdr=False
            )
            blocks.append(
                torch.as_tensor(encoded, dtype=torch.float32, device="cpu").flatten()[:samples]
            )
        result = blocks[0] if len(blocks) == 1 else torch.cat(blocks)
        return _match_original_rank(result, reference=audio)

    def encode_batch(self, audios: list[torch.Tensor], *, sample_rate: int) -> list[torch.Tensor]:
        if not self.ready:
            return audios
        return [self.encode_one(audio, sample_rate=sample_rate) for audio in audios]
