import torch
import torch.nn as nn
import torch.nn.functional as F


def sinkhorn_knopp(matrix: torch.Tensor, iters: int = 5, eps: float = 1e-8) -> torch.Tensor:
    q = torch.exp(matrix)
    q = q / (torch.sum(q, dim=-1, keepdim=True) + eps)
    q = q / (torch.sum(q, dim=-2, keepdim=True) + eps)
    return q

class mHCConnector(nn.Module):
    def __init__(self, n_streams: int, init_scale: float = 0.02):
        super().__init__()
        self.n_streams = n_streams

        self.raw_h_res = nn.Parameter(torch.randn(n_streams, n_streams) * init_scale)
        self.raw_h_pre = nn.Parameter(torch.randn(1, n_streams) * init_scale)
        self.raw_h_post = nn.Parameter(torch.randn(n_streams, 1) * init_scale)

    def get_matrices(self):
        h_res = sinkhorn_knopp(self.raw_h_res, iters=5)
        h_pre = F.softmax(self.raw_h_pre, dim=-1)
        h_post = F.softmax(self.raw_h_post, dim=0)

        return h_res, h_pre, h_post

    def forward(self, x_streams, layer_func):
        h_res, h_pre, h_post = self.get_matrices()

        # b = batch, s = seq, i = input_stream, d = dim, o = output_stream
        x_skip = torch.einsum("oi, bsid -> bsod", h_res, x_streams)
        x_in = torch.einsum("oi, bsid -> bsod", h_pre, x_streams).squeeze(2)
        x_out = layer_func(x_in)

        x_out_expanded = x_out.unsqueeze(2)
        x_processed = torch.einsum("oi, bsid -> bsod", h_post, x_out_expanded)

        return x_skip + x_processed

if __name__ == "__main__":
    b, seq, n, d = 2, 10, 4, 64
    x = torch.randn(b, seq, n, d)

    dummy_layer = nn.Sequential(
        nn.Linear(d, d),
        nn.ReLU(),
        nn.Linear(d, d)
    )

    connector = mHCConnector(n_streams=n)
    output = connector(x, dummy_layer)

    h_res, _, _ = connector.get_matrices()
    print(f"Row sums: {h_res.sum(dim=-1).detach().numpy()}")
    print(f"Col sums: {h_res.sum(dim=-2).detach().numpy()}")

    print(f"Input Shape: {x.shape}")
    print(f"Output Shape: {output.shape}")