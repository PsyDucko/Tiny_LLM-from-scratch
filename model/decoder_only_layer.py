import torch
import torch.nn as nn
import model.multihead_attention as MHA
import model.feed_forward as FF
from optimizers.RMSnorm import RMSnorm
class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        d_ff: int = 2048
    ):
        super().__init__()

        self.multihead_attn = MHA.MultiHeadAttention(
            d_model,
            num_heads,
            num_kv_heads,
            mask=True
        )

        self.ff = FF.FeedForward(d_model, d_ff)

        self.norm1 = RMSnorm(d_model)
        self.norm2 = RMSnorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        use_cache=True,
        position_offset=0
    ):

        attn_output, attn_weights = self.multihead_attn(
            x,
            use_cache=use_cache,
            position_offset=position_offset
        )

        x = self.norm1(x + attn_output)

        ff_output = self.ff(x)

        x = self.norm2(x + ff_output)

        return x, attn_weights