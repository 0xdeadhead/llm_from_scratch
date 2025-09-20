import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(
        self, transform_dim: int, n_heads: int, include_bias: bool, embedding_dim: int
    ):
        super().__init__()
        assert (
            transform_dim % n_heads == 0
        ), "Out dimension from transformation/projection must be multiple of num heads"
        self.key_transforms = nn.Linear(embedding_dim, transform_dim, bias=include_bias)
        self.value_transforms = nn.Linear(
            embedding_dim, transform_dim, bias=include_bias
        )
        self.query_transforms = nn.Linear(
            embedding_dim, transform_dim, bias=include_bias
        )
        self.n_heads = n_heads
        self.dim_per_head = int(embedding_dim / self.n_heads)

    def forward(self, pos_embeddings: torch.Tensor):
        batch_size, context_len, embedding_dim = pos_embeddings.shape
        keys = self.key_transforms(pos_embeddings)
        values = self.query_transforms(pos_embeddings)
        queries = self.query_transforms(pos_embeddings)
        keys = keys.view(batch_size, context_len, self.n_heads, self.dim_per_head)
        values = values.view(batch_size, context_len, self.n_heads, self.dim_per_head)
        queries = queries.view(batch_size, context_len, self.n_heads, self.dim_per_head)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        attention_scores = (queries @ keys.transpose(2, 3)) / torch.sqrt(
            torch.tensor(self.dim_per_head)
        )
        causal_attention_mask = (
            ~torch.tril(torch.ones(context_len, context_len))
            .bool()
            .to(torch.device("mps"))
        )
        attention_scores.masked_fill_(causal_attention_mask, -torch.inf)
        attention_weights = torch.softmax(attention_scores, dim=-1)
        context_embeddings = attention_weights @ values
        return context_embeddings.transpose(1, 2).reshape(
            batch_size, context_len, self.n_heads * self.dim_per_head
        )
