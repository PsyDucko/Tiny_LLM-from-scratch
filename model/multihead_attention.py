import torch
import torch.nn as nn
from optimizers.KV_cache import KV_cache
from optimizers.rope_custom import RopeCustom

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int,num_kv_heads: int, mask: bool=False):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert d_model % num_kv_heads == 0, "d_model must be divisible by num_kv_heads"
        self.max_seq_len = 2048
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.depth = d_model // num_heads
        self.group_size = num_heads // num_kv_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, self.depth * num_kv_heads)
        self.wv = nn.Linear(d_model, self.depth * num_kv_heads)
        self.rope = RopeCustom(self.depth)
        self.mask=mask
        self.dense = nn.Linear(d_model, d_model)
        self.kv_cache = KV_cache(
                            num_kv_heads,
                            self.max_seq_len,
                            self.depth
                        )
        
    
    def split_heads(self, x):
        # For Query
        B, T, _ = x.shape

        x = x.view(
            B, T, self.num_heads, self.depth
        )

        return x.permute(0, 2, 1, 3)


    def split_kv_heads(self, x):
        # For Key and Value
        B, T, _ = x.shape

        x = x.view(
            B, T, self.num_kv_heads, self.depth
        )

        return x.permute(0, 2, 1, 3) 
    
    def forward(
        self,
        x: torch.Tensor,
        mask=None,
        use_cache=True,
        position_offset=0
    ):

        # 1. Project Q, K, V
        Q = self.split_heads(self.wq(x))
        K = self.split_kv_heads(self.wk(x))
        V = self.split_kv_heads(self.wv(x))

        # 2. Apply RoPE BEFORE KV caching
        cos, sin = self.rope(Q, position_offset)

        Q, K = self.rope.apply_rope(
            Q, K, cos, sin
        )

        # 3. Update KV cache with rotated K
        if use_cache:
            K, V = self.kv_cache(K, V)

        # 4. Repeat KV heads for GQA
        K = K.repeat_interleave(
            self.group_size, dim=1
        )

        V = V.repeat_interleave(
            self.group_size, dim=1
        )

        # 5. Calculate attention scores
        scores = torch.matmul(
            Q, K.transpose(-2, -1)
        ) * (self.depth ** -0.5)

        # 6. Causal masking
        if self.mask:

            q_len = Q.size(2)
            kv_len = K.size(2)

            q_positions = torch.arange(
                kv_len - q_len,
                kv_len,
                device=x.device
            )

            k_positions = torch.arange(
                kv_len,
                device=x.device
            )

            causal_mask = (
                k_positions.unsqueeze(0) >
                q_positions.unsqueeze(1)
            )

            scores = scores.masked_fill(
                causal_mask,
                float("-inf")
            )

        # 7. Attention
        attn_weights = torch.softmax(scores, dim=-1)

        output = torch.matmul(attn_weights, V)

        # 8. Merge heads
        output = output.permute(
            0, 2, 1, 3
        ).contiguous()
        B, T, _, _ = output.shape
        output = output.view(
            B, T, self.d_model
        )
        output = self.dense(output)
        return output, attn_weights
