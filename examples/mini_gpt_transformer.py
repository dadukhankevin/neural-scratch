"""
Minimal Causal GPT Transformer (Runnable PyTorch Example for Neural Scratch)
============================================================================
Standard decoder-only Transformer with token + position embeddings,
multi-head causal self-attention, residual stream, GELU feed-forward MLP,
final layer normalization, and next-token prediction head.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 128, max_seq_len: int = 256):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, T = token_ids.shape
        pos = torch.arange(T, device=token_ids.device).unsqueeze(0)
        return self.tok_emb(token_ids) + self.pos_emb(pos)


class MultiHeadCausalSelfAttention(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 8):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)

        mixed = (weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(mixed)


class FeedForwardMLP(nn.Module):
    def __init__(self, d_model: int = 128, expand: int = 4):
        super().__init__()
        self.up = nn.Linear(d_model, d_model * expand)
        self.down = nn.Linear(d_model * expand, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 8, expand: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadCausalSelfAttention(d_model=d_model, n_heads=n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = FeedForwardMLP(d_model=d_model, expand=expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPTTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        n_layers: int = 6,
        n_heads: int = 8,
        expand: int = 4,
    ):
        super().__init__()
        self.embed = TokenAndPositionEmbedding(vocab_size=vocab_size, d_model=d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model=d_model, n_heads=n_heads, expand=expand) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(token_ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = MiniGPTTransformer(vocab_size=128, d_model=128, n_layers=6, n_heads=8)
    tokens = torch.randint(0, 128, (2, 24))
    logits = model(tokens)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 128), tokens[:, 1:].reshape(-1))
    loss.backward()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"OK | params={n_params:,} | logits={tuple(logits.shape)} | loss={loss.item():.4f} | nan={torch.isnan(logits).any().item()}")
