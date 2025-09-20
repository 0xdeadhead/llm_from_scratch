from torch import nn
from src.components.TransformersBlock import TransformersBlock
from src.components.EmbeddingLayer import EmbeddingLayer


class GPT2(nn.Module):
    def __init__(
        self,
        dropout_rate: float,
        context_len: int,
        vocab_size: int,
        embedding_dim: int,
        include_bias: bool,
        n_heads: int,
        n_layers: int,
    ):
        super().__init__()
        self.drop_out_layer = nn.Dropout(p=dropout_rate)
        self.embedding_layer = EmbeddingLayer(
            context_len=context_len, vocab_size=vocab_size, embedding_dim=embedding_dim
        )
        self.transf_blocks = nn.Sequential(
            *[
                TransformersBlock(
                    dropout_rate=dropout_rate,
                    n_heads=n_heads,
                    include_bias=include_bias,
                    input_dim=embedding_dim,
                )
                for _ in range(n_layers)
            ]
        )

        self.final_layer_norm = nn.LayerNorm(embedding_dim)
        self.final_lin_layer = nn.Linear(embedding_dim, vocab_size)

    def forward(self, _inputs):
        positional_embeddings = self.embedding_layer(_inputs)
        positional_embeddings = self.drop_out_layer(positional_embeddings)
        context_embeddings = self.transf_blocks(positional_embeddings)
        return self.final_lin_layer(self.final_layer_norm(context_embeddings))
