import torch
import torch.nn as nn
import model.decoder_only_layer as DL

class decoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int = 2048,
        num_layers: int = 6,
        num_kv_heads: int = None,
        use_cache: bool = True
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            DL.DecoderLayer(d_model, num_heads, num_kv_heads=num_kv_heads, d_ff=d_ff)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x,
        use_cache=False,
        position_offset=0
    ):
        for layer in self.layers:
            x, _ = layer(
                x,
                use_cache=use_cache,
                position_offset=position_offset
            )

        return x