import torch
import torch.nn as nn
import model.decoder_only as DL
import model.embedding as EMB
class TransformerDecoderOnly(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        d_ff: int = 2048,
        num_layers: int = 6,
        max_seq_len: int = 512,
        use_cache: bool = True  
    ):
        super().__init__()

        self.embedding = EMB.TokenEmbedding(
            vocab_size,
            d_model
        )

        # self.positional_encoding = EMB.PositionalEncoding(
        #     d_model,
        #     max_seq_len
        # )

        self.decoder = DL.decoder(
            d_model,
            num_heads,
            d_ff,
            num_kv_heads=num_kv_heads,
            num_layers=num_layers,
            use_cache=use_cache
        )

        self.output_projection = nn.Linear(
            d_model,
            vocab_size
        )

    def forward(self, x: torch.Tensor, use_cache=True, position_offset=0) -> torch.Tensor:
        # x: [B, T]

        x = self.embedding(x)  # [B, T, d_model]
        # x = self.positional_encoding(x)  # [B, T, d_model]

        x = self.decoder(
            x,
            use_cache=use_cache,
            position_offset=position_offset
        )  # [B, T, d_model]

        logits = self.output_projection(x)  # [B, T, vocab_size]

        return logits
    def reset_cache(self):
        for layer in self.decoder.layers:
            layer.multihead_attn.kv_cache.reset()