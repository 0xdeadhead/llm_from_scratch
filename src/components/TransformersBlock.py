from torch import nn

from src.components.MultiHeadAttention import MultiHeadAttention


class TransformersBlock(nn.Module):
    def __init__(
        self, input_dim: int, n_heads: int, include_bias: bool, dropout_rate: float
    ):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.attention_block = MultiHeadAttention(
            embedding_dim=input_dim,
            n_heads=n_heads,
            include_bias=include_bias,
            transform_dim=input_dim,
        )
        self.dropout_layer = nn.Dropout(p=dropout_rate)
        self.layer_norm2 = nn.LayerNorm(input_dim)
        self.FFN = nn.Sequential(
            nn.Linear(input_dim, 4 * input_dim),
            nn.GELU(),
            nn.Linear(4 * input_dim, input_dim),
        )

    def forward(self, _inputs):
        normalized_inputs = self.layer_norm1(_inputs)
        attn_context_embeddings = self.attention_block(normalized_inputs)
        attn_context_embeddings = self.dropout_layer(attn_context_embeddings)
        ffn_inputs = attn_context_embeddings + _inputs
        ffn_norm_inputs = self.layer_norm2(ffn_inputs)
        ffn_outputs = self.FFN(ffn_norm_inputs)
        return self.dropout_layer(ffn_outputs) + ffn_inputs
