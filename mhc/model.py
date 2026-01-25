import torch
import torch.nn as nn

from .block import RMSNorm, mHCTransformerBlock


class mHCModel(nn.Module):
    def __init__(self, vocab_size: int, dim: int, depth: int, n_streams: int, num_heads: int, max_seq_len: int = 1024):
        super().__init__()

        self.dim = dim
        self.n_streams = n_streams

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_seq_len, dim)

        self.layers = nn.ModuleList([
            mHCTransformerBlock(dim, n_streams, num_heads)
            for _ in range(depth)
        ])

        self.final_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        self.lm_head.weight = self.token_emb.weight

    def forward(self, input_ids):
        b, s = input_ids.shape

        pos = torch.arange(0, s, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(pos)

        x_streams = x.unsqueeze(2).expand(-1, -1, self.n_streams, -1).clone()

        for layer in self.layers:
            x_streams = layer(x_streams)

        x_final = x_streams.mean(dim=2)

        x_final = self.final_norm(x_final)
        logits = self.lm_head(x_final)

        return logits

if __name__ == "__main__":
    vocab = 1000
    dim = 128
    depth = 6
    streams = 4

    model = mHCModel(vocab, dim, depth, streams, num_heads=4)
    input_ids = torch.randint(0, vocab, (2, 32))

    logits = model(input_ids)

    print(f"Model Depth: {depth} layers")
    print(f"Input Streams: {streams}")
    print(f"Logits Shape: {logits.shape}")