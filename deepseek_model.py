import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SmolLM2Config:
    vocab_size: int = 49152
    hidden_size: int = 768
    num_hidden_layers: int = 30
    num_attention_heads: int = 12  # Changed to 12 to match hidden_size 768 (head_dim=64)
    num_key_value_heads: int = 12  # Usually same as heads for MLA, but we compress anyway
    intermediate_size: int = 1536
    max_position_embeddings: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    # DeepSeek specific
    compression_ratio: int = 8
    num_experts: int = 8
    num_shared_experts: int = 1
    top_k_experts: int = 2
    moe_update_rate: float = 0.001


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        norm = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(norm + self.eps)
        return self.weight * x_normed


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
    dtype: torch.dtype = torch.float32,
):
    # head_dim must be even
    half_dim = head_dim // 2
    positions = torch.arange(seq_len, device=device, dtype=dtype)
    inv_freq = 1.0 / (base ** (torch.arange(0, half_dim, 1, device=device, dtype=dtype) / half_dim))
    freqs = torch.outer(positions, inv_freq)  # (T, half_dim)
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    x: (B, n_heads, T, head_dim)
    cos, sin: (T, head_dim/2)
    """
    b, h, t, d = x.shape
    half = d // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos = cos[:t].unsqueeze(0).unsqueeze(0)  # (1,1,T,half)
    sin = sin[:t].unsqueeze(0).unsqueeze(0)
    x_rotated_first = x1 * cos - x2 * sin
    x_rotated_second = x1 * sin + x2 * cos
    return torch.cat([x_rotated_first, x_rotated_second], dim=-1)


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.n_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        
        # Latent dimensions
        # q_lora_rank = 192 (from user notes example: 192*768/2) -> let's use explicit calculation
        # If compression_ratio is 8, latent_dim = hidden_size / 8 ? 
        # User example: hidden=768, q_lora_rank=192? That's ratio 4. 
        # Let's stick to the user's example numbers if possible or derive.
        # "compression ratio = 8 (for MLHA)" in assignment.
        # So latent_dim = 768 / 8 = 96? Or is it per head?
        # User example: "kv_proj_d = 768*192", "q_proj_d = 768*192". 192 is latent dim.
        # 768 / 192 = 4. So compression ratio 4? 
        # But assignment says "compression ratio = 8". 
        # Let's use latent_dim = hidden_size // compression_ratio = 768 // 8 = 96.
        
        self.latent_dim = config.hidden_size // config.compression_ratio
        self.q_lora_rank = self.latent_dim
        self.kv_lora_rank = self.latent_dim
        
        # Q Projections
        self.q_down_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=False)
        self.q_up_proj = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        
        # KV Projections (Compressed KV)
        self.kv_down_proj = nn.Linear(config.hidden_size, self.kv_lora_rank, bias=False)
        self.k_up_proj = nn.Linear(self.kv_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.v_up_proj = nn.Linear(self.kv_lora_rank, self.n_heads * self.head_dim, bias=False)
        
        self.out_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        
        # Q Compression
        q_latent = self.q_down_proj(x)
        q = self.q_up_proj(q_latent) # (B, T, n_heads * head_dim)
        
        # KV Compression
        kv_latent = self.kv_down_proj(x)
        k = self.k_up_proj(kv_latent)
        v = self.v_up_proj(kv_latent)

        # Reshape
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # RoPE (Applied to Q and K)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Attention
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False, # Mask handles causality
        )

        # Output
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.out_proj(y)
        return y


class DeepSeekExpertLayer(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        # SwiGLU
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DeepSeekMoE(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.num_shared = config.num_shared_experts
        self.top_k = config.top_k_experts
        self.update_rate = config.moe_update_rate

        # Shared Experts
        self.shared_experts = nn.ModuleList([
            DeepSeekExpertLayer(config) for _ in range(self.num_shared)
        ])
        
        # Routed Experts
        self.routed_experts = nn.ModuleList([
            DeepSeekExpertLayer(config) for _ in range(self.num_experts)
        ])
        
        # Router
        self.router = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        self.register_buffer("routing_bias", torch.zeros(self.num_experts))
        
        # Load balancing tracking (detached)
        self.register_buffer("expert_load", torch.zeros(self.num_experts))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        x_flat = x.view(-1, C) # (B*T, C)
        
        # Shared Experts
        shared_out = 0
        for expert in self.shared_experts:
            shared_out = shared_out + expert(x_flat)
        if self.num_shared > 1:
            shared_out = shared_out / self.num_shared # Average if multiple shared? Or sum? Usually sum or independent. Let's sum.
            # Actually, DeepSeek V3 paper says shared experts are just added.
            pass
            
        # Router
        router_logits = self.router(x_flat) # (B*T, num_experts)
        # Add bias for load balancing
        biased_logits = router_logits + self.routing_bias
        
        # Top-K
        routing_probs = F.softmax(biased_logits, dim=-1)
        top_k_probs, top_k_indices = torch.topk(routing_probs, self.top_k, dim=-1)
        
        # Normalize top-k probs
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        
        # Routing
        routed_out = torch.zeros_like(x_flat)
        
        # Naive loop implementation (can be optimized with scatter/gather)
        # For clarity and correctness first
        
        # Update load (detached)
        with torch.no_grad():
            # Calculate load: sum of probs for each expert
            # Or just count? "how much an expert is being used"
            # DeepSeek V3: "Auxiliary-loss-free load balancing strategy"
            # "update_bias_terms... linked the update_rate with the load_diff"
            # We need to track load for the batch.
            batch_load = torch.zeros_like(self.expert_load)
            # One-hot encoding of selected experts
            selected_hot = F.one_hot(top_k_indices, num_classes=self.num_experts).sum(dim=1).float()
            batch_load = selected_hot.mean(dim=0) # Average usage across batch
            
            # Update bias (Loss-Free Load Balancing)
            # bias -= update_rate * (load - target_load)
            # target_load = top_k / num_experts
            target_load = self.top_k / self.num_experts
            load_diff = batch_load - target_load
            self.routing_bias -= self.update_rate * load_diff
            
        
        # Apply experts
        # We need to process each expert's assigned tokens
        # To avoid slow loops, we can iterate over experts
        
        for i, expert in enumerate(self.routed_experts):
            # Find which tokens selected this expert
            # top_k_indices: (Batch, top_k)
            # mask: (Batch, top_k) boolean
            mask = (top_k_indices == i)
            
            if mask.any():
                # Get indices of tokens that selected this expert
                # We need to know WHICH of the top_k slots it occupied to get the prob
                # mask is (Batch, top_k)
                
                # Flatten batch for easier indexing
                # We are already flattened to (B*T, C)
                
                # Get row indices where expert i was selected
                row_indices, col_indices = torch.where(mask)
                
                # Extract inputs
                selected_inputs = x_flat[row_indices]
                
                # Run expert
                expert_out = expert(selected_inputs)
                
                # Scale by probability
                # Get corresponding probs
                scaling = top_k_probs[row_indices, col_indices].unsqueeze(-1)
                expert_out = expert_out * scaling
                
                # Add to output
                routed_out.index_add_(0, row_indices, expert_out)

        final_out = shared_out + routed_out
        return final_out.view(B, T, C)


class TransformerBlock(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = MultiHeadLatentAttention(config)
        self.norm2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = DeepSeekMoE(config)
        self.resid_scale = 1.0 / math.sqrt(2.0)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Attention block
        h = self.norm1(x)
        h = self.attn(h, cos, sin, attn_mask=attn_mask)
        x = x + self.resid_scale * h

        # MoE block
        h2 = self.norm2(x)
        h2 = self.mlp(h2)
        x = x + self.resid_scale * h2
        return x


class SmolLM2Model(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_hidden_layers)])
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.register_buffer(
            "attn_mask",
            torch.triu(torch.full((config.max_position_embeddings, config.max_position_embeddings), float("-inf")), 1),
            persistent=False,
        )

        self.rope_cache = None  # (cos, sin) to be built lazily

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 1.0 / math.sqrt(self.config.hidden_size)
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Embedding):
            std = 1.0 / math.sqrt(self.config.hidden_size)
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def _build_rope_cache(self, device, dtype, seq_len: int):
        cos, sin = precompute_rope_cache(
            seq_len=seq_len,
            head_dim=self.config.hidden_size // self.config.num_attention_heads,
            device=device,
            base=self.config.rope_theta,
            dtype=dtype,
        )
        self.rope_cache = (cos, sin)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None):
        """
        input_ids: (B, T)
        labels: (B, T) or None
        """
        B, T = input_ids.shape
        if T > self.config.max_position_embeddings:
            raise ValueError(f"Sequence length {T} exceeds model maximum {self.config.max_position_embeddings}")

        device = input_ids.device
        x = self.embed_tokens(input_ids)  # (B,T,C)

        # build RoPE cache on demand
        if (self.rope_cache is None) or (self.rope_cache[0].size(0) < T or self.rope_cache[0].device != device):
            self._build_rope_cache(device=device, dtype=x.dtype, seq_len=self.config.max_position_embeddings)

        cos, sin = self.rope_cache

        # causal mask for attn scores: (1,1,T,T)
        attn_mask = self.attn_mask[:T, :T].unsqueeze(0).unsqueeze(0)  # (1,1,T,T)

        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask=attn_mask)

        x = self.final_norm(x)
        logits = self.lm_head(x)  # (B,T,V)

        loss = None
        if labels is not None:
            # predict token t from tokens up to t-1
            logits_shifted = logits[:, :-1, :].contiguous()
            labels_shifted = labels[:, 1:].contiguous()
            logits_flat = logits_shifted.view(-1, self.vocab_size)
            labels_flat = labels_shifted.view(-1)
            loss = F.cross_entropy(logits_flat, labels_flat, ignore_index=-100)

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Simple greedy / top-k sampling generation.
        """
        self.eval()
        generated = input_ids

        for _ in range(max_new_tokens):
            if generated.size(1) > self.config.max_position_embeddings:
                generated = generated[:, -self.config.max_position_embeddings :]

            logits, _ = self.forward(generated)
            logits = logits[:, -1, :] / max(temperature, 1e-6)  # (B,V)

            if top_k is not None:
                top_vals, _ = torch.topk(logits, top_k)
                min_topk = top_vals[:, -1].unsqueeze(-1)
                logits = torch.where(logits < min_topk, torch.full_like(logits, float("-inf")), logits)

            probs = F.softmax(logits, dim=-1)
            next_ids = torch.multinomial(probs, num_samples=1)  # (B,1)
            generated = torch.cat([generated, next_ids], dim=1)

        return generated
