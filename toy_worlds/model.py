"""The transformer trained on the toy worlds: one MLP block, then two attention blocks.

The first block has no attention, so the state after it at a person's name depends only on the person.
Every swap replaces that state.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

HEADS = 4


class Block(nn.Module):
    def __init__(self, width, attention):
        super().__init__()
        self.attention = attention
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        if attention:
            self.attn_norm = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3 * width)
            self.attn_out = nn.Linear(width, width)

    def forward(self, x):
        if self.attention:
            batch, length, width = x.shape
            qkv = self.qkv(self.attn_norm(x)).view(batch, length, 3, HEADS, width // HEADS)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)
            mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.attn_out(mixed.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.mlp_norm(x))


class Transformer(nn.Module):
    def __init__(self, vocab, width, blocks=3, length=4):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(length, width)
        self.blocks = nn.ModuleList(Block(width, attention=i > 0) for i in range(blocks))
        self.norm = nn.LayerNorm(width)
        self.unembed = nn.Linear(width, vocab, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens, swap=None):
        """Logits at every position. `swap` replaces the state at the first token after the first block."""
        x = self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == 0 and swap is not None:
                x = torch.cat([swap[:, None], x[:, 1:]], 1)
        return self.unembed(self.norm(x))

    @torch.no_grad()
    def states(self, tokens):
        """The state at the first token: after the embeddings, then after each block."""
        x = self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        out = [x]
        for block in self.blocks:
            out.append(block(out[-1]))
        return [x[:, 0].float().cpu() for x in out]
