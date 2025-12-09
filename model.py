# model.py
# SmolLM2 / LLaMA-like model implementation
# - GQA (grouped query attention)
# - RoPE with precomputed cos/sin and start_pos support (cache-friendly)
# - RMSNorm, Gated MLP (SiLU)
# - KV cache support for autoregressive inference
#
# Notes:
# - Default config values match SmolLM2-135M (hidden_size=576, n_layer=30, n_head=9, n_kv_heads=3, intermediate_size=1536)
# - Forward semantics:
#     logits = model(input_ids)                      # training/simple usage
#     logits, past = model(input_ids, use_cache=True) # inference, returns past_key_values
#     model(input_ids, past_key_values=past, use_cache=True)  # continue generation
#
# Tested shapes carefully; follow GQA shapes exactly.

from dataclasses import dataclass
from typing import Optional, Tuple, List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SmolConfig:
    hidden_size: int = 576
    num_hidden_layers: int = 30
    num_attention_heads: int = 9
    num_key_value_heads: int = 3
    intermediate_size: int = 1536
    vocab_size: int = 49152
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    rope_theta: float = 10000.0
    # additional options
    use_cache: bool = True
    # DeepSeek Architecture configs
    compression_ratio: int = 4
    num_experts: int = 8
    num_shared_experts: int = 1
    top_k: int = 2

    @property
    def num_routed_experts(self):
        return self.num_experts - self.num_shared_experts


# -------------------------
# Small building blocks
# -------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        # x (..., dim)
        variance = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)
        return x_normed * self.weight


def get_activation(name: str):
    if name == "silu":
        return F.silu
    if name == "gelu":
        return F.gelu
    raise ValueError(f"Unsupported activation: {name}")


# -------------------------
# RoPE (precomputed cos/sin)
# -------------------------
class RoPE(nn.Module):
    """
    Rotary positional embeddings implemented with precomputed cos/sin buffers.
    This is numerically stable and cache-friendly. It supports 'start_pos' so that
    during autoregressive decoding you can provide the offset for the current chunk.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 8192, theta: float = 10000.0, device=None, dtype=torch.float32):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))  # (head_dim/2)
        # precompute (max_seq_len, head_dim/2)
        t = torch.arange(max_seq_len, dtype=inv_freq.dtype)
        freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim/2)
        # produce cos and sin of shape (max_seq_len, head_dim)
        emb = torch.cat([freqs, freqs], dim=-1)  # (max_seq_len, head_dim)
        cos = emb.cos()  # (max_seq_len, head_dim)
        sin = emb.sin()
        # Register as buffers so they move with model.device
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def rotate_half(x):
        # x: (..., head_dim)
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary(self, x: torch.Tensor, start_pos: int = 0):
        """
        x: (batch, n_heads, seq_len, head_dim)
        returns: x with RoPE applied
        """
        seq_len = x.shape[2]
        cos = self.cos[start_pos:start_pos + seq_len].to(x.device).unsqueeze(0).unsqueeze(0)  # (1,1,seq,head_dim)
        sin = self.sin[start_pos:start_pos + seq_len].to(x.device).unsqueeze(0).unsqueeze(0)
        # apply: x * cos + rotate_half(x) * sin
        return x * cos + self.rotate_half(x) * sin


# -------------------------
# Attention with GQA (Grouped Query Attention)
# -------------------------
# -------------------------
# Multi-Head Latent Attention (DeepSeek V2/V3 style)
# -------------------------
class MultiHeadLatentAttention(nn.Module):
    def __init__(self, cfg: SmolConfig):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.compression_ratio = cfg.compression_ratio
        
        # Compression dimensions
        self.latent_dim = cfg.hidden_size // cfg.compression_ratio
        
        # Compressed KV Projection (Matrix M decomposed into D and U)
        self.kv_proj_d = nn.Linear(self.hidden_size, self.latent_dim, bias=False)
        
        # Compressed Q Projection
        self.q_proj_d = nn.Linear(self.hidden_size, self.latent_dim, bias=False)
        
        # Uncompress KQV Projections
        self.k_proj_u = nn.Linear(self.latent_dim, self.hidden_size//2, bias=False)
        self.v_proj_u = nn.Linear(self.latent_dim, self.hidden_size, bias=False) # Full hidden size for V
        self.q_proj_u = nn.Linear(self.latent_dim, self.hidden_size//2, bias=False)
        
        # RoPE Key Components. K is built from X. Q is built from q_proj_d
        # The user image implies separate RoPE/pe sections. 
        # Usually in MLA: 
        # q = [q_pe, q_content]
        # k = [k_pe, k_content]
        # Here we follow the structure: separate linear layers for RoPE components.
        # Assuming head_dim accounts for both content and PE parts if we are concatenating,
        # but the user image shows rope_k and rope_q targeting hidden_size//2.
        # We will assume:
        # q_content comes from q_proj_u (width hidden_size//2)
        # k_content comes from k_proj_u (width hidden_size//2)
        # q_rope comes from rope_q (width hidden_size//2)
        # k_rope comes from rope_k (width hidden_size//2)
        # Total head_dim effectively becomes (hidden_size//2 + hidden_size//2) / num_heads = hidden_size / num_heads
        # Wait, if output of u projections is hidden_size//2, and we have num_heads, 
        # then per-head dim is (hidden_size//2)/num_heads. 
        # But standard head_dim is hidden_size/num_heads.
        # The image shows: 
        # self.k_proj_u -> hidden_size//2
        # self.rope_k -> hidden_size//2
        # So we concatenate them to get hidden_size total? Or is it per head?
        # The image sends k_proj_u output AND rope_k output to be concatenated probably?
        # Let's look at the forward pass in typical MLA.
        # Actually usually MLA generates a shared latent, then projects to Heads.
        # Here the projections are to `hidden_size//2`.
        # If we concatenate content and rope parts, we get `hidden_size`. 
        # Then we split into heads. `hidden_size / num_heads` = `head_dim`. 
        # So yes, this matches `self.head_dim` calculated above.
        
        self.rope_k = nn.Linear(self.hidden_size, self.hidden_size//2, bias=False)
        self.rope_q = nn.Linear(self.latent_dim, self.hidden_size//2, bias=False)
        
        # Output Projection
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        
        # RoPE Embeddings. Half size for RoPE components relative to full head dim? 
        # No, rope_k outputs hidden_size//2. 
        # Divided by num_heads -> head_dim//2.
        # So we need RoPE for this dimension.
        self.rotary_emb = RoPE(head_dim=self.head_dim//2, theta=cfg.rope_theta)

    def forward(self, x, attention_mask=None, past_key_value=None, use_cache=False, start_pos=0):
        B, T, _ = x.shape
        
        # 1. Compress / Latent
        # cKV = kv_proj_d(x)
        c_kv = self.kv_proj_d(x) # (B, T, latent_dim)
        
        # cQ = q_proj_d(x)
        c_q = self.q_proj_d(x) # (B, T, latent_dim)
        
        # 2. Uncompress / Generate Heads
        # Q content
        q_content = self.q_proj_u(c_q) # (B, T, hidden_size//2)
        q_rope = self.rope_q(c_q)      # (B, T, hidden_size//2)
        
        # K content
        k_content = self.k_proj_u(c_kv) # (B, T, hidden_size//2)
        
        # K RoPE - NOTE: The image shows rope_k takes 'hidden_size' (which is x?), not c_kv.
        # "K is built from X" in comments.
        k_rope = self.rope_k(x)         # (B, T, hidden_size//2)
        
        # V content
        v = self.v_proj_u(c_kv)         # (B, T, hidden_size)
        
        # 3. Reshape and RoPE
        # We need to reshape to (B, num_heads, T, head_dim//2) for the split parts
        
        # Q
        q_content = q_content.contiguous().view(B, T, self.num_heads, self.head_dim//2).transpose(1, 2)
        q_rope = q_rope.contiguous().view(B, T, self.num_heads, self.head_dim//2).transpose(1, 2)
        
        # K
        k_content = k_content.contiguous().view(B, T, self.num_heads, self.head_dim//2).transpose(1, 2)
        k_rope = k_rope.contiguous().view(B, T, self.num_heads, self.head_dim//2).transpose(1, 2)
        
        # V
        v = v.contiguous().view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE to the rope parts
        q_rope = self.rotary_emb.apply_rotary(q_rope, start_pos=start_pos)
        k_rope = self.rotary_emb.apply_rotary(k_rope, start_pos=start_pos)
        
        # Concatenate content and rope
        # q = [q_content, q_rope]
        q = torch.cat([q_content, q_rope], dim=-1) # (B, num_heads, T, head_dim)
        k = torch.cat([k_content, k_rope], dim=-1) # (B, num_heads, T, head_dim)
        
        # 4. KV Caching
        # In MLA, we technically only need to cache the compressed latent c_kv and k_rope?
        # But for compatibility with standard attention interface and simplicity 'k, v',
        # we can cache the expanded k and v.
        # However, one of MLA's benefits is compressing cache.
        # "Standard" MLA implementation caches the compressed c_kv.
        # But this implementation expands immediately. 
        # For this refactor, let's keep it simple and cache the expanded K/V to minimize changes to inference logic loop,
        # UNLESS the user explicitly wants the memory savings now. 
        # The user image doesn't explicitly show the caching mechanism, just the projections.
        # Let's stick to standard KV caching for now to ensure correctness of the forward pass first.
        
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
            
        present = None
        if use_cache:
            present = (k, v)
            
        # 5. Attention
        # (B, n_heads, T, head_dim) * (B, n_heads, S, head_dim).T
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        
        if attention_mask is not None:
             attn_scores = attn_scores + attention_mask
        else:
            # Causal mask: prevent attending to future tokens
            T_curr = q.shape[2]
            S_curr = k.shape[2]
            
            if S_curr > T_curr:
                # Inference with cache: new tokens can attend to all cached tokens + themselves causally
                # Create mask: for new token at relative position i, it can attend to positions [0, ..., start_pos + i]
                mask = torch.full((T_curr, S_curr), float("-inf"), device=x.device, dtype=attn_scores.dtype)
                for i in range(T_curr):
                    # New token at relative position i can attend to all positions up to start_pos + i
                    mask[i, :start_pos + i + 1] = 0.0
            else:
                # Training mode: standard causal mask (lower triangular)
                mask = torch.triu(torch.ones((T_curr, S_curr), device=x.device, dtype=attn_scores.dtype) * float("-inf"), diagonal=1)
            
            attn_scores = attn_scores + mask.unsqueeze(0).unsqueeze(0)

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_probs, v)
        
        # 6. Output
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, self.hidden_size)
        out = self.o_proj(attn_output)
        
        if use_cache:
            return out, present
        return out


# -------------------------
# FeedForward (Gated)
# -------------------------
# -------------------------
# DeepSeek MoE
# -------------------------
class DeepSeekExpertLayer(nn.Module):
    def __init__(self, hidden_size, intermediate_size, hidden_act="silu"):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act = get_activation(hidden_act)

    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))

class DeepSeekMoE(nn.Module):
    def __init__(self, cfg: SmolConfig):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.intermediate_size = cfg.intermediate_size
        self.num_experts = cfg.num_experts
        self.num_shared_experts = cfg.num_shared_experts
        self.num_routed_experts = cfg.num_routed_experts
        self.top_k = cfg.top_k
        
        # Shared experts
        self.shared_experts = nn.ModuleList([
            DeepSeekExpertLayer(self.hidden_size, self.intermediate_size, cfg.hidden_act)
            for _ in range(self.num_shared_experts)
        ])
        
        # Routed experts
        self.routed_experts = nn.ModuleList([
            DeepSeekExpertLayer(self.hidden_size, self.intermediate_size, cfg.hidden_act)
            for _ in range(self.num_routed_experts)
        ])
        
        # Router components
        self.router = nn.Linear(self.hidden_size, self.num_routed_experts, bias=False)
        self.routing_bias = nn.Parameter(torch.zeros(self.num_routed_experts))

    def forward(self, x):
        # x: (B, T, hidden_size)
        B, T, H = x.shape
        x_flat = x.view(-1, H) # (B*T, H)
        
        # Shared experts forward
        shared_output = torch.zeros_like(x_flat)
        for expert in self.shared_experts:
            shared_output += expert(x_flat)
            
        # Routed experts forward
        router_logits = self.router(x_flat) + self.routing_bias  # (B*T, n_routed)
        
        # Top-k routing
        routing_probs = F.softmax(router_logits, dim=-1)
        top_k_probs, top_k_indices = torch.topk(routing_probs, self.top_k, dim=-1) # (B*T, k)
        
        # Normalize weights
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        # -----------------------------
        # AUXILIARY LOAD BALANCING LOSS
        # -----------------------------
        # Mean load per expert: average probability over batch
        load = routing_probs.mean(dim=0)  # shape: (num_routed_experts,)

        # Target: uniform distribution over experts
        num_experts = self.num_routed_experts
        balance_loss = (load * (load * num_experts)).sum()
        self.last_aux_loss = balance_loss

        routed_output = torch.zeros_like(x_flat)
        
        # Create a mask for each expert
        # Efficient implementation usually separates inputs by expert, processes, then combines.
        # For simplicity/readability here: loop over experts (slow but correct). 
        # Optimized approach: scatter/gather.
        
        # Naive loop over top_k (since k is small, usually 2)
        # But indices are per token.
        # Better: Loop over experts.
        for i, expert in enumerate(self.routed_experts):
            # i is the expert index in the list
            # Find which tokens chose this expert
            # top_k_indices shape (Batch, k)
            
            # (Batch, k) == i -> (Batch, k) boolean
            is_chosen = (top_k_indices == i)
            # (Batch,) boolean - true if expert i is in top k for this token
            batch_mask = is_chosen.any(dim=-1)
            
            if batch_mask.any():
                # Extract tokens that chose this expert
                chosen_tokens = x_flat[batch_mask] # (n_chosen, H)
                expert_out = expert(chosen_tokens)
                
                # We need to add this back weighted by the probability
                # Get the probability for this expert for these tokens
                # is_chosen gives location in top_k. One token might have selected expert i twice? (unlikely/k excluded)
                # Usually topk returns unique unless logits identical.
                
                # Probabilities for this expert:
                # We need to pick entry from top_k_probs where top_k_indices == i
                
                # Let's expand prob ref
                # We only need the prob corresponding to 'i'
                # (Batch, k)
                prob_mask = torch.zeros_like(top_k_probs)
                prob_mask[is_chosen] = top_k_probs[is_chosen]
                
                # sum across k dimension to get the prob for expert i for each token (0 if not chosen)
                prob_for_i = prob_mask.sum(dim=-1) # (Batch,)
                
                prob_for_i_selected = prob_for_i[batch_mask].unsqueeze(-1) # (n_chosen, 1)
                
                # Scale output
                weighted_expert_out = expert_out * prob_for_i_selected
                
                # Scatter add back
                # indexed add: routed_output[batch_mask] += weighted_expert_out
                # But in-place modification with boolean mask can be tricky for gradients? 
                # Ideally index_add.
                
                # Indices where batch_mask is true
                indices = torch.nonzero(batch_mask).squeeze(-1)
                routed_output.index_add_(0, indices, weighted_expert_out)
                
        final_output = shared_output + routed_output
        return final_output.view(B, T, H), self.last_aux_loss


# -------------------------
# Transformer Block
# -------------------------
# -------------------------
# Transformer Block
# -------------------------
class LlamaDecoderLayer(nn.Module):
    def __init__(self, cfg: SmolConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = MultiHeadLatentAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = DeepSeekMoE(cfg)
        
    def forward(
        self, 
        x: torch.Tensor,
        attention_mask=None,
        past_key_value=None,
        use_cache=False,
        start_pos=0
    ):
        # ---- Self-attention ----
        residual = x
        x = self.input_layernorm(x)

        if use_cache:
            attn_out, present = self.self_attn(
                x,
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                use_cache=True,
                start_pos=start_pos
            )
        else:
            attn_out = self.self_attn(
                x,
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                use_cache=False,
                start_pos=start_pos
            )
            present = None

        x = residual + attn_out

        # ---- Feedforward (MoE) ----
        residual = x
        x = self.post_attention_layernorm(x)

        ff_out, aux_loss = self.mlp(x)   # <-- Correct unpack

        x = residual + ff_out

        # ---- Output ----
        if use_cache:
            return x, present, aux_loss
        return x, aux_loss



# -------------------------
# Full Model
# -------------------------
# -------------------------
# Full Model
# -------------------------
class SmolLM(nn.Module):
    def __init__(self, cfg: SmolConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([LlamaDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        # weight tying
        try:
            self.lm_head.weight = self.embed_tokens.weight
        except Exception:
            pass

        self.apply(self._init_weights)

    def _init_weights(self, module):
        # LLaMA/SmolLM initialization
        if isinstance(module, nn.Linear):
            # Special rule for attention output projection
            # Adjusted for LlamaDecoderLayer and MultiHeadLatentAttention
            if hasattr(self, "layers") and any(module is layer.self_attn.o_proj for layer in self.layers):
                # LLaMA/SmolLM2 style: smaller std for o_proj
                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=1.0 / math.sqrt(self.cfg.num_hidden_layers * self.cfg.hidden_size)
                )
            else:
                # All other linear layers
                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=1.0 / math.sqrt(self.cfg.hidden_size)
                )

        elif isinstance(module, nn.Embedding):
            # Standard embedding init (LLaMA style: std=0.02)
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        elif isinstance(module, RMSNorm):
            # RMSNorm always starts with all-ones weight
            nn.init.ones_(module.weight)


    def forward(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False
    ):
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids)

        present_kvs = [] if use_cache else None
        start_pos = 0

        if past_key_values is not None and len(past_key_values) > 0:
            cached_len = past_key_values[0][0].shape[2]
            start_pos = cached_len

        aux_losses = []

        # ---- MAIN LAYER LOOP ----
        for i, layer in enumerate(self.layers):
            pkv = past_key_values[i] if past_key_values is not None else None

            if use_cache:
                x, present, aux_loss = layer(
                    x,
                    attention_mask=None,
                    past_key_value=pkv,
                    use_cache=True,
                    start_pos=start_pos
                )
                present_kvs.append(present)
            else:
                x, aux_loss = layer(
                    x,
                    attention_mask=None,
                    past_key_value=pkv,
                    use_cache=False,
                    start_pos=start_pos
                )

            aux_losses.append(aux_loss)

        # ---- FINAL NORM + LM HEAD ----
        x = self.norm(x)
        logits = self.lm_head(x)

        # ---- AGGREGATE AUX LOSS ----
        total_aux_loss = torch.stack(aux_losses).mean()

        # ---- RETURN VALUES ----
        if use_cache:
            return logits, present_kvs, total_aux_loss

        return logits, total_aux_loss



