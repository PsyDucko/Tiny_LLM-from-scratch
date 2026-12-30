
import torch
import torch.nn as nn


class RopeCustom(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()

        assert dim % 2 == 0, "RoPE dimension must be even"

        self.dim = dim

        inv_freq = 1.0 / (
            base ** (
                torch.arange(0, dim, 2).float() / dim
            )
        )

        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x, position_offset=0):
        # x: [B, H, T, D]

        seq_len = x.size(2)

        t = torch.arange(
            position_offset,
            position_offset + seq_len,
            device=x.device,
            dtype=self.inv_freq.dtype
        )

        freqs = torch.outer(t, self.inv_freq)

        emb = torch.cat((freqs, freqs), dim=-1)

        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]

        return cos, sin

    @staticmethod
    def rotate_half(x):

        x1 = x[..., :x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]

        return torch.cat((-x2, x1), dim=-1)

    @staticmethod
    def apply_rope(q, k, cos, sin):

        q = q * cos + RopeCustom.rotate_half(q) * sin
        k = k * cos + RopeCustom.rotate_half(k) * sin

        return q, k
