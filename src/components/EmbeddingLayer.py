import torch
from torch import nn


class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, context_len: int):
        super().__init__()
        self.token_embedding_layer = nn.Embedding(vocab_size, embedding_dim)
        self.positional_encoding_layer = nn.Embedding(context_len, embedding_dim)
        self.context_len = context_len

    def forward(self, _inputs):
        pos_embeddings = self.positional_encoding_layer(
            torch.arange(self.context_len).to(torch.device("mps"))
        )
        return (
            self.token_embedding_layer(_inputs) + pos_embeddings[: _inputs.shape[1], :]
        )
