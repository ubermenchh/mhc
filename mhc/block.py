import torch
import torch.nn as nn

from .connector import mHCConnector


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.norm(p=2, dim=-1, keepdim=True)
        x_norm = x / (norm + self.eps)
        return self.scale * x_norm

class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        return self.net(x)

class mHCTransformerBlock(nn.Module):
    def __init__(self, dim: int, n_streams: int, num_heads: int, mlp_ratio: int = 4):
        super().__init__()

        self.attn_norm = RMSNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.attn_connector = mHCConnector(n_streams=n_streams)

        self.mlp_norm = RMSNorm(dim)
        self.mlp = FeedForward(dim, dim * mlp_ratio)
        self.mlp_connector = mHCConnector(n_streams=n_streams)

    def _attention_wrapper(self, x):
        x_norm = self.attn_norm(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        return attn_out

    def _mlp_wrapper(self, x):
        x_norm = self.mlp_norm(x)
        return self.mlp(x_norm)

    def forward(self, x_streams):
        x_streams = self.attn_connector(x_streams, self._attention_wrapper)
        x_streams = self.mlp_connector(x_streams, self._mlp_wrapper)

        return x_streams

if __name__=="__main__":
    b, seq, streams, dim = 2, 32, 4, 128

    block = mHCTransformerBlock(dim=dim, n_streams=streams, num_heads=4)
    x = torch.randn(b, seq, streams, dim)
    output = block(x)

    print(f"Block Input:  {x.shape}")
    print(f"Block Output: {output.shape}")