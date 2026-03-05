import inspect
import os

import torch
import torch.nn.functional as F


def load_attention_backend():
    """Select the best available attention backend for the current CUDA device."""
    if not torch.cuda.is_available():
        return {"kind": "sdpa", "name": "PyTorch SDPA", "detail": "CUDA unavailable"}

    major, minor = torch.cuda.get_device_capability()
    errors = []

    # Blackwell path: prefer FA4 if it is installed.
    if major >= 10:
        try:
            from flash_attn.cute import flash_attn_func as fa4_flash_attn_func

            return {
                "kind": "fa4",
                "name": "Flash Attention 4",
                "detail": f"compute capability {major}.{minor}",
                "fn": fa4_flash_attn_func,
                "signature": inspect.signature(fa4_flash_attn_func),
            }
        except Exception as exc:
            errors.append(f"FA4 unavailable: {exc}")

    # Hopper path: keep the original kernels-community FA3 backend.
    if major >= 9:
        try:
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
            from kernels import get_kernel

            fa3 = get_kernel("varunneal/flash-attention-3").flash_attn_interface
            return {
                "kind": "fa3",
                "name": "Flash Attention 3",
                "detail": f"compute capability {major}.{minor}",
                "fn": fa3.flash_attn_func,
            }
        except Exception as exc:
            errors.append(f"FA3 unavailable: {exc}")

    detail = "; ".join(errors) if errors else f"compute capability {major}.{minor}"
    return {"kind": "sdpa", "name": "PyTorch SDPA", "detail": detail}


def _sdpa_attention(q, k, v, window_size, enable_gqa):
    Tq, Tk = q.size(2), k.size(2)
    window = window_size[0]
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)
    if Tq == 1:
        if window >= 0 and window < Tk:
            start = max(0, Tk - (window + 1))
            k, v = k[:, :, start:, :], v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)
    device = q.device
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx
    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)


def flash_attention(backend, q, k, v, causal=False, window_size=(-1, -1)):
    """Unified attention wrapper over FA4, FA3, and PyTorch SDPA."""
    if backend["kind"] == "fa4":
        fn = backend["fn"]
        try:
            return fn(q, k, v, causal=causal, window_size=window_size)
        except TypeError:
            left, right = window_size
            try:
                return fn(q, k, v, causal=causal, window_size_left=left, window_size_right=right)
            except TypeError:
                return fn(q, k, v, causal=causal)

    if backend["kind"] == "fa3":
        return backend["fn"](q, k, v, causal=causal, window_size=window_size)

    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)
