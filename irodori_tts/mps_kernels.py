"""Fused Metal compute shaders for Apple Silicon (MPS) inference via torch.mps.compile_shader.

All kernels are compiled once per process (~60 ms) and support float32, float16 and bfloat16
activations with float32 internal accumulation for numerical stability.
"""

from __future__ import annotations

from functools import cache

import torch

_METAL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

template <typename T>
inline void adaln_rmsnorm_impl(
    device T* residual,
    device const T* update,
    device const T* gate,
    device const T* shift,
    device const T* scale_plus_one,
    device T* out,
    constant uint& D,
    constant float& eps,
    constant uint& has_update,
    constant uint& has_shift,
    uint row,
    uint tid,
    uint tg_size,
    threadgroup float* sdata
) {
    ulong base = ulong(row) * ulong(D);
    float sum_sq = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float val = float(residual[base + i]);
        if (has_update) {
            val += float(gate[i]) * float(update[base + i]);
            T r_val = T(val);
            residual[base + i] = r_val;
            val = float(r_val);
        }
        sum_sq += val * val;
    }
    sum_sq = simd_sum(sum_sq);
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0u) {
        sdata[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint n_sg = (tg_size + 31u) >> 5u;
        float v = (lane < n_sg) ? sdata[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) {
            sdata[0] = rsqrt(v / float(D) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sdata[0];
    for (uint i = tid; i < D; i += tg_size) {
        float val = float(residual[base + i]);
        float y = val * inv_rms * float(scale_plus_one[i]);
        if (has_shift) {
            y += float(shift[i]);
        }
        out[base + i] = T(y);
    }
}

#define DEFINE_ADALN_KERNEL(SUFFIX, T)                                        \
kernel void adaln_rmsnorm_##SUFFIX(                                           \
    device T* residual [[buffer(0)]],                                         \
    device const T* update [[buffer(1)]],                                     \
    device const T* gate [[buffer(2)]],                                       \
    device const T* shift [[buffer(3)]],                                      \
    device const T* scale_plus_one [[buffer(4)]],                             \
    device T* out [[buffer(5)]],                                              \
    constant uint& D [[buffer(6)]],                                           \
    constant float& eps [[buffer(7)]],                                        \
    constant uint& has_update [[buffer(8)]],                                  \
    constant uint& has_shift [[buffer(9)]],                                   \
    uint row [[threadgroup_position_in_grid]],                                \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint tg_size [[threads_per_threadgroup]]                                  \
) {                                                                           \
    threadgroup float sdata[32];                                              \
    adaln_rmsnorm_impl<T>(                                                    \
        residual, update, gate, shift, scale_plus_one, out,                   \
        D, eps, has_update, has_shift, row, tid, tg_size, sdata               \
    );                                                                        \
}

DEFINE_ADALN_KERNEL(f32, float)
DEFINE_ADALN_KERNEL(f16, half)
DEFINE_ADALN_KERNEL(bf16, bfloat)

// Fused per-head Q/K RMSNorm + Half-RoPE + transpose scatter into [target | context] K/V buffers.
// One threadgroup handles one (b, s, h) head with tg_size == Dh (Dh even, <= 256).
template <typename T>
inline void qkv_norm_rope_scatter_impl(
    device const T* qkvg,
    device const T* q_norm_w,
    device const T* k_norm_w,
    device const float* cos_t,
    device const float* sin_t,
    device T* q_out,
    device T* k_buf,
    device T* v_buf,
    constant uint& S,
    constant uint& S_tot,
    constant uint& H,
    constant uint& Dh,
    constant uint& B_cs,
    constant float& eps,
    uint3 tgid,
    uint tid,
    threadgroup float* sq_q,
    threadgroup float* sq_k
) {
    uint h = tgid.x;
    uint s = tgid.y;
    uint b = tgid.z;
    uint D = H * Dh;
    uint half_h = H >> 1u;

    ulong in_base = ulong(b * S + s) * ulong(4u * D) + ulong(h * Dh);
    float qv = float(qkvg[in_base + tid]);
    float kv = float(qkvg[in_base + D + tid]);
    T vv = qkvg[in_base + 2u * D + tid];

    float q_sq = simd_sum(qv * qv);
    float k_sq = simd_sum(kv * kv);
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    if (lane == 0u) {
        sq_q[sg] = q_sq;
        sq_k[sg] = k_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (Dh + 31u) >> 5u;
    float q_tot = 0.0f;
    float k_tot = 0.0f;
    for (uint i = 0u; i < n_sg; ++i) {
        q_tot += sq_q[i];
        k_tot += sq_k[i];
    }
    float q_inv = rsqrt(q_tot / float(Dh) + eps);
    float k_inv = rsqrt(k_tot / float(Dh) + eps);

    uint w_idx = h * Dh + tid;
    qv = float(T(qv * q_inv * float(q_norm_w[w_idx])));
    kv = float(T(kv * k_inv * float(k_norm_w[w_idx])));

    if (h < half_h) {
        uint pair = tid >> 1u;
        uint is_odd = tid & 1u;
        float q_other = simd_shuffle_xor(qv, 1u);
        float k_other = simd_shuffle_xor(kv, 1u);
        uint b_cs = (B_cs == 1u) ? 0u : b;
        ulong cs_idx = ulong(b_cs * S + s) * ulong(Dh >> 1u) + ulong(pair);
        float c = cos_t[cs_idx];
        float sn = sin_t[cs_idx];
        if (is_odd == 0u) {
            qv = qv * c - q_other * sn;
            kv = kv * c - k_other * sn;
        } else {
            qv = q_other * sn + qv * c;
            kv = k_other * sn + kv * c;
        }
    }

    ulong q_idx = (ulong(b * H + h) * ulong(S) + ulong(s)) * ulong(Dh) + ulong(tid);
    ulong kv_idx = (ulong(b * H + h) * ulong(S_tot) + ulong(s)) * ulong(Dh) + ulong(tid);
    q_out[q_idx] = T(qv);
    k_buf[kv_idx] = T(kv);
    v_buf[kv_idx] = vv;
}

#define DEFINE_QKV_KERNEL(SUFFIX, T)                                          \
kernel void qkv_norm_rope_scatter_##SUFFIX(                                   \
    device const T* qkvg [[buffer(0)]],                                       \
    device const T* q_norm_w [[buffer(1)]],                                   \
    device const T* k_norm_w [[buffer(2)]],                                   \
    device const float* cos_t [[buffer(3)]],                                  \
    device const float* sin_t [[buffer(4)]],                                  \
    device T* q_out [[buffer(5)]],                                            \
    device T* k_buf [[buffer(6)]],                                            \
    device T* v_buf [[buffer(7)]],                                            \
    constant uint& S [[buffer(8)]],                                           \
    constant uint& S_tot [[buffer(9)]],                                       \
    constant uint& H [[buffer(10)]],                                          \
    constant uint& Dh [[buffer(11)]],                                         \
    constant uint& B_cs [[buffer(12)]],                                       \
    constant float& eps [[buffer(13)]],                                       \
    uint3 tgid [[threadgroup_position_in_grid]],                              \
    uint tid [[thread_index_in_threadgroup]]                                  \
) {                                                                           \
    threadgroup float sq_q[8];                                                \
    threadgroup float sq_k[8];                                                \
    qkv_norm_rope_scatter_impl<T>(                                            \
        qkvg, q_norm_w, k_norm_w, cos_t, sin_t, q_out, k_buf, v_buf,          \
        S, S_tot, H, Dh, B_cs, eps, tgid, tid, sq_q, sq_k                     \
    );                                                                        \
}

DEFINE_QKV_KERNEL(f32, float)
DEFINE_QKV_KERNEL(f16, half)
DEFINE_QKV_KERNEL(bf16, bfloat)

template <typename T>
inline void transpose_sigmoid_gate_impl(
    device const T* y,
    device const T* qkvg,
    device T* out,
    constant uint& S,
    constant uint& H,
    constant uint& Dh,
    uint3 gid
) {
    uint col = gid.x;
    uint s = gid.y;
    uint b = gid.z;
    uint D = H * Dh;
    if (col >= D) return;
    uint h = col / Dh;
    uint d = col % Dh;
    ulong y_idx = (ulong(b * H + h) * ulong(S) + ulong(s)) * ulong(Dh) + ulong(d);
    ulong g_idx = ulong(b * S + s) * ulong(4u * D) + ulong(3u * D + col);
    float yv = float(y[y_idx]);
    float gv = float(qkvg[g_idx]);
    float sig = 1.0f / (1.0f + exp(-gv));
    out[ulong(b * S + s) * ulong(D) + ulong(col)] = T(yv * sig);
}

#define DEFINE_GATE_KERNEL(SUFFIX, T)                                         \
kernel void transpose_sigmoid_gate_##SUFFIX(                                  \
    device const T* y [[buffer(0)]],                                          \
    device const T* qkvg [[buffer(1)]],                                       \
    device T* out [[buffer(2)]],                                              \
    constant uint& S [[buffer(3)]],                                           \
    constant uint& H [[buffer(4)]],                                           \
    constant uint& Dh [[buffer(5)]],                                          \
    uint3 gid [[thread_position_in_grid]]                                     \
) {                                                                           \
    transpose_sigmoid_gate_impl<T>(y, qkvg, out, S, H, Dh, gid);              \
}

DEFINE_GATE_KERNEL(f32, float)
DEFINE_GATE_KERNEL(f16, half)
DEFINE_GATE_KERNEL(bf16, bfloat)

template <typename T>
inline void swiglu_impl(
    device const T* up,
    device T* out,
    constant uint& H,
    uint2 gid
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= H) return;
    ulong base = ulong(row) * ulong(2u * H);
    float a = float(up[base + col]);
    float b = float(up[base + H + col]);
    float s = a / (1.0f + exp(-a));
    out[ulong(row) * ulong(H) + ulong(col)] = T(s * b);
}

#define DEFINE_SWIGLU_KERNEL(SUFFIX, T)                                       \
kernel void swiglu_##SUFFIX(                                                  \
    device const T* up [[buffer(0)]],                                         \
    device T* out [[buffer(1)]],                                              \
    constant uint& H [[buffer(2)]],                                           \
    uint2 gid [[thread_position_in_grid]]                                     \
) {                                                                           \
    swiglu_impl<T>(up, out, H, gid);                                          \
}

DEFINE_SWIGLU_KERNEL(f32, float)
DEFINE_SWIGLU_KERNEL(f16, half)
DEFINE_SWIGLU_KERNEL(bf16, bfloat)

template <typename T>
inline void snake1d_impl(
    device const T* x,
    device const T* alpha,
    device T* y,
    constant uint& C,
    constant uint& Tlen,
    uint3 gid
) {
    uint t = gid.x;
    uint c = gid.y;
    uint b = gid.z;
    if (t >= Tlen || c >= C) return;
    ulong idx = (ulong(b) * ulong(C) + ulong(c)) * ulong(Tlen) + ulong(t);
    float xv = float(x[idx]);
    float a = float(alpha[c]);
    float s = sin(a * xv);
    y[idx] = T(xv + (s * s) / (a + 1.0e-9f));
}

#define DEFINE_SNAKE_KERNEL(SUFFIX, T)                                        \
kernel void snake1d_##SUFFIX(                                                 \
    device const T* x [[buffer(0)]],                                          \
    device const T* alpha [[buffer(1)]],                                      \
    device T* y [[buffer(2)]],                                                \
    constant uint& C [[buffer(3)]],                                           \
    constant uint& Tlen [[buffer(4)]],                                        \
    uint3 gid [[thread_position_in_grid]]                                     \
) {                                                                           \
    snake1d_impl<T>(x, alpha, y, C, Tlen, gid);                               \
}

DEFINE_SNAKE_KERNEL(f32, float)
DEFINE_SNAKE_KERNEL(f16, half)
DEFINE_SNAKE_KERNEL(bf16, bfloat)

// Fused overlap-add + crop + bias for ConvTranspose1d(K = 2*S, stride = S, padding = S/2).
// Input y has contiguous shape (B, T_in, 2, C_out, S) from F.linear(x_t, w_gemm).
// Output out has contiguous shape (B, C_out, T_in * S).
template <typename T>
inline void conv_transpose_overlap_add_impl(
    device const T* y,
    device const T* bias,
    device T* out,
    constant uint& T_in,
    constant uint& C_out,
    constant uint& S,
    constant uint& P,
    constant uint& has_bias,
    uint3 gid
) {
    uint n = gid.x;
    uint c = gid.y;
    uint b = gid.z;
    uint L_out = T_in * S;
    if (n >= L_out || c >= C_out) return;
    uint r = n + P;
    uint t_lo = r / S;
    uint s_lo = r - t_lo * S;
    ulong cs = ulong(C_out) * ulong(S);
    ulong frame_stride = 2ul * cs;
    ulong c_off = ulong(c) * ulong(S) + ulong(s_lo);
    ulong b_base = ulong(b) * ulong(T_in) * frame_stride;
    float acc = has_bias ? float(bias[c]) : 0.0f;
    if (t_lo < T_in) {
        acc += float(y[b_base + ulong(t_lo) * frame_stride + c_off]);
    }
    if (t_lo > 0u) {
        acc += float(y[b_base + ulong(t_lo - 1u) * frame_stride + cs + c_off]);
    }
    out[(ulong(b) * ulong(C_out) + ulong(c)) * ulong(L_out) + ulong(n)] = T(acc);
}

#define DEFINE_CT_OLA_KERNEL(SUFFIX, T)                                       \
kernel void conv_transpose_overlap_add_##SUFFIX(                              \
    device const T* y [[buffer(0)]],                                          \
    device const T* bias [[buffer(1)]],                                       \
    device T* out [[buffer(2)]],                                              \
    constant uint& T_in [[buffer(3)]],                                        \
    constant uint& C_out [[buffer(4)]],                                       \
    constant uint& S [[buffer(5)]],                                           \
    constant uint& P [[buffer(6)]],                                           \
    constant uint& has_bias [[buffer(7)]],                                    \
    uint3 gid [[thread_position_in_grid]]                                     \
) {                                                                           \
    conv_transpose_overlap_add_impl<T>(                                       \
        y, bias, out, T_in, C_out, S, P, has_bias, gid                        \
    );                                                                        \
}

DEFINE_CT_OLA_KERNEL(f32, float)
DEFINE_CT_OLA_KERNEL(f16, half)
DEFINE_CT_OLA_KERNEL(bf16, bfloat)
"""

_DTYPE_SUFFIX = {
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
}


@cache
def _library():
    return torch.mps.compile_shader(_METAL_SOURCE)


def _kernel(prefix: str, dtype: torch.dtype):
    suffix = _DTYPE_SUFFIX.get(dtype)
    if suffix is None:
        raise ValueError(f"Unsupported MPS kernel dtype: {dtype}")
    return getattr(_library(), f"{prefix}_{suffix}")


def adaln_rmsnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    scale_plus_one: torch.Tensor,
    out: torch.Tensor,
    *,
    eps: float,
    has_update: bool,
    has_shift: bool = True,
) -> torch.Tensor:
    """Optionally commit ``residual += gate * update`` in place, then compute
    ``out = rms_norm(residual) * scale_plus_one + (shift if has_shift else 0)``."""
    d = residual.shape[-1]
    rows = residual.numel() // d
    tg = 256 if d >= 256 else max(32, ((d + 31) // 32) * 32)
    _kernel("adaln_rmsnorm", residual.dtype)(
        residual,
        update,
        gate,
        shift,
        scale_plus_one,
        out,
        d,
        float(eps),
        1 if has_update else 0,
        1 if has_shift else 0,
        threads=(rows * tg,),
        group_size=(tg,),
    )
    return out


def qkv_norm_rope_scatter(
    qkvg: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    q_out: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    eps: float,
) -> None:
    """Fused Q/K head RMSNorm, Half-RoPE on first H/2 heads, and scatter into (B, H, S_tot, Dh)."""
    b, s, _ = qkvg.shape
    s_tot = k_buf.shape[2]
    b_cs = cos_t.shape[0]
    _kernel("qkv_norm_rope_scatter", qkvg.dtype)(
        qkvg,
        q_norm_w,
        k_norm_w,
        cos_t,
        sin_t,
        q_out,
        k_buf,
        v_buf,
        s,
        s_tot,
        heads,
        head_dim,
        b_cs,
        float(eps),
        threads=(heads * head_dim, s, b),
        group_size=(head_dim, 1, 1),
    )


def transpose_sigmoid_gate(
    y: torch.Tensor,
    qkvg: torch.Tensor,
    out: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Compute ``out[b, s, d] = y[b, h, s, dh] * sigmoid(qkvg[b, s, 3*D + d])``."""
    b, _, s, _ = y.shape
    d = heads * head_dim
    tg = min(256, d)
    _kernel("transpose_sigmoid_gate", y.dtype)(
        y,
        qkvg,
        out,
        s,
        heads,
        head_dim,
        threads=(d, s, b),
        group_size=(tg, 1, 1),
    )
    return out


def swiglu(up: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Compute ``out = silu(up[..., :H]) * up[..., H:]``."""
    h = out.shape[-1]
    rows = out.numel() // h
    tg = min(256, h)
    _kernel("swiglu", up.dtype)(
        up,
        out,
        h,
        threads=(h, rows),
        group_size=(tg, 1),
    )
    return out


def snake1d(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Fused Snake1d activation for (B, C, T) contiguous MPS tensors."""
    xc = x.contiguous()
    y = torch.empty_like(xc)
    b, c, t_len = xc.shape
    tg = min(256, max(1, t_len))
    _kernel("snake1d", xc.dtype)(
        xc,
        alpha.contiguous(),
        y,
        c,
        t_len,
        threads=(t_len, c, b),
        group_size=(tg, 1, 1),
    )
    return y


def conv_transpose_overlap_add(
    y: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    t_in: int,
    c_out: int,
    stride: int,
    padding: int,
) -> torch.Tensor:
    """Overlap-add + crop + bias from GEMM output ``(B, T_in, 2*C_out*S)`` to ``(B, C_out, T_in*S)``."""
    yc = y.contiguous()
    b = yc.shape[0]
    l_out = t_in * stride
    out = torch.empty((b, c_out, l_out), device=yc.device, dtype=yc.dtype)
    has_bias = bias is not None
    bias_buf = bias.contiguous() if has_bias else yc.new_empty(1)
    tg = min(256, max(1, l_out))
    _kernel("conv_transpose_overlap_add", yc.dtype)(
        yc,
        bias_buf,
        out,
        t_in,
        c_out,
        stride,
        padding,
        1 if has_bias else 0,
        threads=(l_out, c_out, b),
        group_size=(tg, 1, 1),
    )
    return out
