
import torch
import torch.nn as nn

class KV_cache(nn.Module):
    def __init__(self, num_kv_heads, max_seq_len, depth):
        super().__init__()

        self.max_seq_len = max_seq_len
        self.cache_index = 0

        self.register_buffer(
            "k_cache", None, persistent=False
        )
        self.register_buffer(
            "v_cache", None, persistent=False
        )

    def forward(self, k, v):
        # k, v: [B, H_kv, T, depth]

        B, H, T, D = k.shape
        print("New K shape:", k.shape)
        print("New V shape:", v.shape)
        print("Cache index before:", self.cache_index)
        if self.k_cache is None:
            self.k_cache = torch.zeros(
                B, H, self.max_seq_len, D,
                device=k.device, dtype=k.dtype
            )
            self.v_cache = torch.zeros_like(self.k_cache)

        if self.cache_index + T > self.max_seq_len:
            raise ValueError("KV cache overflow")

        self.k_cache[
            :, :, self.cache_index:self.cache_index + T, :
        ] = k.detach()

        self.v_cache[
            :, :, self.cache_index:self.cache_index + T, :
        ] = v.detach()

        self.cache_index += T
       

        # Your existing cache operations

        print("Cache index after:", self.cache_index)
        print("Cached K shape:", self.k_cache[:, :, :self.cache_index, :].shape)
        return (
            self.k_cache[:, :, :self.cache_index, :],
            self.v_cache[:, :, :self.cache_index, :]
        )

    def reset(self):
        self.cache_index = 0
