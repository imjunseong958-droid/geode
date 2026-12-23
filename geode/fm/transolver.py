"""GEODE 0006 Transolver-3 Physics-Token Foundation Encoder with Canonical 8-Axiom Prompt.

Adopts Transolver-3's associative tiled Physics-Attention (strictly O(N) compute and
O(tile_size * M + M^2) memory) conditioned on the canonical 8-Axiom u16 bitmask
(T=0x0001..R=0x0080, bitwise OR for coupled multiphysics systems).

Outputs a resolution-independent global low-rank deflation basis `V_theta in R^{N x r}`
(plus optional warm-start `u_0`), designed to be smoothed once and amortized via Balanced
Neumann-Neumann (BNN) SPD Deflation across timesteps, Newton/contact steps, and IFT adjoints.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from geode.spec import GEODE_AXIOM_BITS, GEODE_AXIOM_COUNT, GeodeFMConfig


def axiom_mask_to_prompt(axiom_mask: int | Tensor, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Convert canonical 8-axiom `u16` bitmask (scalar or `(B,)`) to normalized prompt `a / sqrt(||a||_0)`."""
    if isinstance(axiom_mask, int):
        bits = [1.0 if (axiom_mask & b) != 0 else 0.0 for b in GEODE_AXIOM_BITS]
        vec = torch.tensor(bits, dtype=dtype, device=device)
        cnt = vec.sum().clamp_min(1.0)
        return vec / cnt.sqrt()
    mask_t = axiom_mask.to(device=device, dtype=torch.long)
    bits_t = torch.tensor(GEODE_AXIOM_BITS, dtype=torch.long, device=device)
    if mask_t.ndim == 0:
        vec = ((mask_t & bits_t) != 0).to(dtype)
        return vec / vec.sum().clamp_min(1.0).sqrt()
    vec = ((mask_t.unsqueeze(-1) & bits_t.unsqueeze(0)) != 0).to(dtype)
    return vec / vec.sum(dim=-1, keepdim=True).clamp_min(1.0).sqrt()


class Transolver3PhysicsAttention(nn.Module):
    """Associative tiled Physics-Attention (Transolver-3): O(N) compute, O(tile * M + M^2) memory.

    Instead of materializing the full `(B, H, N, M)` slice weight tensor across all `N` nodes,
    accumulates physics tokens `T = sum_tile W_tile^T X_tile` and normalization `Z = sum_tile W_tile^T 1`
    in streaming chunks of `tile_size`, runs `M x M` multi-head self-attention on the global tokens,
    and deslices back in tiles. Exact algebraic identity with untiled Physics-Attention.
    """

    def __init__(self, d_model: int, num_heads: int, num_tokens: int, tile_size: int = 4096):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_tokens = num_tokens
        self.tile_size = max(1, int(tile_size))

        # Associative fused projections (Transolver-3: single in_proj + slice_proj, no redundant copies)
        self.in_proj = nn.Linear(d_model, d_model)
        self.slice_proj = nn.Linear(self.head_dim, num_tokens)
        self.temperature = nn.Parameter(torch.full((1, num_heads, 1, 1), 0.5))

        # Global token self-attention (M x M)
        self.qkv_tok = nn.Linear(self.head_dim, 3 * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

    def _slice_weights(self, x_tile: Tensor) -> Tensor:
        """Compute soft slice weights `(B, H, T_tile, M)` for a spatial tile."""
        temp = self.temperature.clamp(0.1, 4.0)
        return F.softmax(self.slice_proj(x_tile) / temp, dim=-1)

    def forward(self, x: Tensor, tiled: Optional[bool] = None) -> Tensor:
        """Apply Physics-Token Attention to `x: (B, N, D)` returning `(B, N, D)`."""
        B, N, D = x.shape
        H, Dh, M = self.num_heads, self.head_dim, self.num_tokens
        use_tiling = (N > self.tile_size) if tiled is None else tiled

        # Project once to (B, H, N, Dh)
        fx = self.in_proj(x).view(B, N, H, Dh).transpose(1, 2)

        if not use_tiling:
            w = self._slice_weights(fx)  # (B, H, N, M)
            norm = w.sum(dim=2, keepdim=False).unsqueeze(-1).clamp_min(1e-6)  # (B, H, M, 1)
            tokens = torch.einsum("bhnm,bhnd->bhmd", w, fx) / norm
            qkv = self.qkv_tok(tokens).chunk(3, dim=-1)
            q, k, v = qkv
            attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(Dh), dim=-1)
            tok_out = torch.matmul(attn, v)  # (B, H, M, Dh)
            out = torch.einsum("bhnm,bhmd->bhnd", w, tok_out)
            return self.out_proj(out.transpose(1, 2).reshape(B, N, D))

        # Pass 1: streaming tiled slice accumulation (never allocates full (B, H, N, M))
        tok_num = torch.zeros((B, H, M, Dh), dtype=fx.dtype, device=fx.device)
        tok_den = torch.zeros((B, H, M, 1), dtype=fx.dtype, device=fx.device)
        tile = self.tile_size
        for start in range(0, N, tile):
            end = min(N, start + tile)
            ft = fx[:, :, start:end, :]
            wt = self._slice_weights(ft)
            tok_num = tok_num + torch.einsum("bhnm,bhnd->bhmd", wt, ft)
            tok_den = tok_den + wt.sum(dim=2).unsqueeze(-1)
        tokens = tok_num / tok_den.clamp_min(1e-6)

        # Global M x M token self-attention
        q, k, v = self.qkv_tok(tokens).chunk(3, dim=-1)
        attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(Dh), dim=-1)
        tok_out = torch.matmul(attn, v)

        # Pass 2: streaming tiled deslice
        out_chunks = []
        for start in range(0, N, tile):
            end = min(N, start + tile)
            ft = fx[:, :, start:end, :]
            wt = self._slice_weights(ft)
            out_chunks.append(torch.einsum("bhnm,bhmd->bhnd", wt, tok_out))
        out = torch.cat(out_chunks, dim=2)
        return self.out_proj(out.transpose(1, 2).reshape(B, N, D))


class _TransolverBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_tokens: int, tile_size: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = Transolver3PhysicsAttention(d_model, num_heads, num_tokens, tile_size=tile_size)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, x: Tensor, tiled: Optional[bool] = None) -> Tensor:
        x = x + self.attn(self.ln1(x), tiled=tiled)
        x = x + self.mlp(self.ln2(x))
        return x


class GeodeFM(nn.Module):
    """GEODE 0006 Operator-Space Foundation Model (Transolver-3 + 8-Axiom Prompt -> `V_theta`)."""

    def __init__(self, cfg: GeodeFMConfig):
        super().__init__()
        self.cfg = cfg
        self.node_embed = nn.Sequential(
            nn.Linear(cfg.in_features, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.axiom_embed = nn.Sequential(
            nn.Linear(GEODE_AXIOM_COUNT, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.blocks = nn.ModuleList(
            [_TransolverBlock(cfg.d_model, cfg.num_heads, cfg.num_tokens, cfg.tile_size) for _ in range(cfg.num_layers)]
        )
        self.out_norm = nn.LayerNorm(cfg.d_model)
        self.basis_head = nn.Linear(cfg.d_model, cfg.rank)
        self.warm_head: Optional[nn.Linear] = nn.Linear(cfg.d_model, 1) if cfg.use_warm_start else None

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        node_features: Tensor,
        axiom_mask: int | Tensor,
        tiled: Optional[bool] = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Predict raw deflation basis `V_theta` of shape `(N, r)` or `(B, N, r)` (and optional `u0`)."""
        squeeze = node_features.ndim == 2
        x = node_features.unsqueeze(0) if squeeze else node_features
        B, N, _ = x.shape

        prompt = axiom_mask_to_prompt(axiom_mask, device=x.device, dtype=x.dtype)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0).expand(B, -1)
        h = self.node_embed(x) + self.axiom_embed(prompt).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, tiled=tiled)
        h = self.out_norm(h)
        v_theta = self.basis_head(h)  # (B, N, r)
        if self.warm_head is not None:
            u0 = self.warm_head(h).squeeze(-1)  # (B, N)
            if squeeze:
                return v_theta.squeeze(0), u0.squeeze(0)
            return v_theta, u0
        return v_theta.squeeze(0) if squeeze else v_theta
