import torch.nn as nn
import torch
from einops import einsum


def softmax(x: torch.Tensor, i: int = -1) -> torch.Tensor:
    x_max = torch.max(x, dim=i, keepdim=True)[0]
    e_x = torch.exp(x - x_max)
    return e_x / e_x.sum(dim=i, keepdim=True)


class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        k_exp = torch.arange(0, self.d_k, 2, device=self.device)
        inv_freq = 1.0 / self.theta ** (k_exp / self.d_k)
        position = torch.arange(self.max_seq_len, device=self.device)
        freqs = torch.outer(position, inv_freq)
        cos_cached = torch.cos(freqs)
        sin_cached = torch.sin(freqs)
        self.register_buffer("cos_cached", cos_cached, persistent=False)
        self.register_buffer("sin_cached", sin_cached, persistent=False)
        

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos_cached = self.cos_cached[token_positions]
        sin_cached = self.sin_cached[token_positions]
        
        even_x = x[..., 0::2]
        odd_x = x[..., 1::2]
        new_even_x = cos_cached * even_x - sin_cached * odd_x
        new_odd_x = sin_cached * even_x + cos_cached * odd_x
        paired = torch.stack([new_even_x, new_odd_x], dim=-1)

        return paired.flatten(-2)




def silu(x):
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    def __init__(self,  d_model: int,d_ff: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.dtype = dtype
        self.w1 = Linear(self.d_model, self.d_ff, device=self.device, dtype=self.dtype)
        self.w2 = Linear(self.d_ff, self.d_model, device=self.device, dtype=self.dtype)
        self.w3 = Linear(self.d_model, self.d_ff, device=self.device, dtype=self.dtype)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.w1(x)
        b = self.w3(x)
        return self.w2(silu(a)*b)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(torch.ones(self.d_model, device=self.device, dtype=self.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        tau = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x = x / tau * self.weight
        return x.to(in_dtype)


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(torch.empty(self.num_embeddings, self.embedding_dim, device=self.device, dtype=self.dtype))
        self.initialize_weights()
    
    def initialize_weights(self):
        nn.init.trunc_normal_(self.weight, mean=0, std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids.long()]


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features, device=self.device, dtype=self.dtype))
        self.initialize_weights()

    def initialize_weights(self):
        std = (2 / (self.in_features + self.out_features)) ** 0.5
        nn.init.trunc_normal_(self.weight, mean=0, std=std, a=-3*std, b=3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.weight, "... input, output input -> ... output")