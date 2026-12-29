import torch.nn as nn
import torch
from einops import einsum
from cs336_basics.nn_utils import *

def scaled_dot_product_attention(Q, K, V, mask=None) -> torch.Tensor:
    dk = Q.size(-1)
    scores = einsum(Q, K, "... q d_k, ... k d_k -> ... q k") * (dk ** -0.5)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = softmax(scores, -1)
    return einsum(attn, V, "... q k, ... k d_v -> ... q d_v") 




class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, rope_theta: float | None = None, device=None, dtype=None):
        super().__init__()
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.rope = RoPE(rope_theta, d_model // num_heads, context_length, device=device) if rope_theta is not None else None
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, device=device, dtype=dtype, max_seq_len=context_length, rope=self.rope) 
            for _ in range(num_layers)
            ])
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        return self.lm_head(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, device=None, dtype=None, theta: float | None = None, max_seq_len: int = 2048, rope=None):
        super().__init__()
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, device=device, dtype=dtype, theta=theta, max_seq_len=max_seq_len, rope=rope)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
            
    def forward(self, in_features: torch.Tensor, token_positions: None | torch.Tensor = None) -> torch.Tensor:
        if token_positions is None:
            token_positions = torch.arange(in_features.shape[-2], device=in_features.device)
        x = in_features + self.attn(self.ln1(in_features), token_positions)
        x = x + self.ffn(self.ln2(x))
        return x
  

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, device=None, dtype=None, theta: float | None = None, max_seq_len: int = 2048, rope=None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // self.num_heads
        self.qkv_proj = Linear(d_model, d_model * 3, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.rope = RoPE(theta, self.head_dim, max_seq_len, device=device) if theta is not None and rope is None else rope

    def forward(self,  in_features: torch.Tensor, token_positions: None | torch.Tensor = None) -> torch.Tensor:
        *b, t, d = in_features.shape
        qkv = self.qkv_proj(in_features).view(*b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=-3)
        q = q.transpose(-3, -2)
        k = k.transpose(-3, -2)
        v = v.transpose(-3, -2)
        if self.rope is not None and token_positions is not None:
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)
        mask =  torch.tril(torch.ones(t, t, device=in_features.device, dtype=torch.bool))
        attn = scaled_dot_product_attention(q, k, v, mask)
        out = attn.transpose(-3, -2).reshape(*b, t, d)
        return self.output_proj(out)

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



if __name__ == "__main__":
    vocab_size = 50257
    context_length = 16384
    d_model = 1600
    num_layers = 48
    num_heads = 25
    d_ff = 4288
    with torch.device("meta"):
        model = TransformerLM(vocab_size=vocab_size, context_length=context_length, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff)
        params = sum(p.numel() for p in model.parameters())
        print(f"Number of parameters: {params}, bytes: {params*4}")

    p_emb = vocab_size * d_model
    p_lm_head = vocab_size * d_model
    flops_p_lm_head = 2 * vocab_size * d_model * context_length
    p_ln_final = d_model
    p_attn = d_model * d_model * 4
    flops_p_attn = 2 * d_model * d_model * context_length * 4 
    p_ffn = d_model * d_ff * 3
    flops_p_ffn = 2 * d_model * d_ff * context_length * 3
    p_blocks = num_layers * (d_model * 2 + p_attn + p_ffn)
    flops_attn_scores = 2 * d_model * context_length * context_length + 2 * d_model * context_length * context_length
    flops_p_blocks = num_layers * (flops_p_attn + flops_p_ffn + flops_attn_scores)
    p_total = p_emb + p_lm_head + p_ln_final + p_blocks
    flops_total = flops_p_lm_head + flops_p_blocks
    print(f"Number of parameters: {p_total/1e9:.2f} B, bytes: {p_total*4/1e9:.2f} GB \n"
    f"p_lm_head percentage: {p_lm_head / p_total * 100:.2f}% \n"
    f"p_attn percentage: {48 * p_attn / p_total * 100:.2f}% \n"
    f"p_ffn percentage: {48 * p_ffn / p_total * 100:.2f}% \n"
    f"p_ln_final percentage: {p_ln_final / p_total * 100:.2f}% \n"
    f"p_embeddings percentage: {p_emb / p_total * 100:.2f}% \n"
    )
    
    print(f"Number of FLOPS: {flops_total/1e12:.2f} TFLOPS \n"
    f"flops_p_lm_head percentage: {flops_p_lm_head / flops_total * 100:.2f}% \n"
    f"flops_p_attn percentage: {48 * flops_p_attn / flops_total * 100:.2f}% \n"
    f"flops_p_ffn percentage: {48 * flops_p_ffn / flops_total * 100:.2f}% \n"
    f"flops_attn_scores percentage: {48 * flops_attn_scores / flops_total * 100:.2f}% \n"
    )
