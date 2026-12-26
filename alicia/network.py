"""Inference networks for Alicia-B and Alicia-P."""

import torch
import torch.nn.functional as F
from torch import nn


def apply_rope(x, cos_cache, sin_cache):
    """Rotate pairs of query or key coordinates at each position."""
    x_even = x[..., 0::2]  # (batch, nhead, seq_len, d_head // 2)
    x_odd = x[..., 1::2]

    # Broadcast: (seq_len, d_head//2) -> (1, 1, seq_len, d_head//2)
    cos = cos_cache[None, None, :, :]
    sin = sin_cache[None, None, :, :]

    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos

    # Interleave back: stack along last dim then reshape
    return torch.stack([out_even, out_odd], dim=-1).reshape(x.shape)


class CenterRelativeBias(nn.Module):
    """Per-head query and key biases relative to the center of the 65-base window."""

    def __init__(self, nhead, seq_len):
        super().__init__()
        self.query_bias = nn.Parameter(torch.zeros(nhead, seq_len))
        self.key_bias = nn.Parameter(torch.zeros(nhead, seq_len))

    def forward(self):
        """Returns bias matrix of shape (nhead, seq_len, seq_len)."""
        return self.query_bias.unsqueeze(2) + self.key_bias.unsqueeze(1)


class EncoderLayer(nn.Module):
    """Post-norm Transformer with rotary attention and a learned positional bias."""

    def __init__(self, d_model, nhead, dim_feedforward):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.d_head = d_model // nhead

        # Multi-head attention projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_out = nn.Linear(d_model, d_model)

        # FFN (same structure as PyTorch's TransformerEncoderLayer)
        self.ffn_linear1 = nn.Linear(d_model, dim_feedforward)
        self.ffn_linear2 = nn.Linear(dim_feedforward, d_model)

        # Post-Norm (matching PyTorch default)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, rope_cos, rope_sin, center_bias):
        batch, seq, _ = x.shape

        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Reshape: (batch, seq, d_model) -> (batch, nhead, seq, d_head)
        Q = Q.view(batch, seq, self.nhead, self.d_head).transpose(1, 2)
        K = K.view(batch, seq, self.nhead, self.d_head).transpose(1, 2)
        V = V.view(batch, seq, self.nhead, self.d_head).transpose(1, 2)

        Q = apply_rope(Q, rope_cos, rope_sin)
        K = apply_rope(K, rope_cos, rope_sin)
        attn_out = F.scaled_dot_product_attention(Q, K, V, attn_mask=center_bias)
        # Reshape back: (batch, nhead, seq, d_head) -> (batch, seq, d_model)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq, self.d_model)
        x = self.norm1(x + self.W_out(attn_out))
        ffn_out = self.ffn_linear2(F.gelu(self.ffn_linear1(x)))
        return self.norm2(x + ffn_out)


class PairFusion(nn.Module):
    def __init__(self, d_h: int = 32, d_p: int = 64):
        super().__init__()
        self.linear = nn.Linear(2 * d_h, d_p, bias=True)
        self.activation = nn.GELU()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.activation(self.linear(torch.cat((a, b), dim=-1)))


class AliciaB(nn.Module):
    """Predict allele composition and genotype from the central position."""

    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(19, 256)
        # Keep the position table for strict checkpoint loading. Attention uses RoPE.
        self.register_buffer("sinusoidal_pe", torch.empty(1, 65, 256))
        self.register_buffer("rope_cos", torch.empty(65, 16))
        self.register_buffer("rope_sin", torch.empty(65, 16))
        self.center_bias = CenterRelativeBias(8, 65)
        self.encoder_layers = nn.ModuleList(EncoderLayer(256, 8, 1024) for _ in range(4))
        self.L4 = nn.Linear(256, 256)
        self.L5_1 = nn.Linear(256, 128)
        self.L5_2 = nn.Linear(256, 128)
        self.Y_gt21_logits = nn.Linear(128, 21)
        self.Y_genotype_logits = nn.Linear(128, 3)

    def forward_from_projection(self, x):
        bias = self.center_bias()
        for layer in self.encoder_layers:
            x = layer(x, self.rope_cos, self.rope_sin, bias)
        center = F.selu(self.L4(x[:, 32, :]))
        gt21 = self.Y_gt21_logits(F.selu(self.L5_1(center)))
        genotype = self.Y_genotype_logits(F.selu(self.L5_2(center)))
        return torch.cat([F.softmax(gt21, dim=-1), F.softmax(genotype, dim=-1)], dim=1)

    def forward(self, x):
        return self.forward_from_projection(self.input_projection(x))


class AliciaP(nn.Module):
    """All-read projection plus a symmetric pair of haplotype embeddings."""

    def __init__(self):
        super().__init__()
        self.backbone = AliciaB()
        self.shared_hap_block = nn.GRU(19, 16, bidirectional=True, batch_first=True)
        self.pair_fusion = PairFusion()
        self.phase_projection = nn.Linear(64, 256, bias=False)

    def forward(self, x_all, x_h1, x_h2):
        main = self.backbone.input_projection(x_all)
        h1, _ = self.shared_hap_block(x_h1)
        h2, _ = self.shared_hap_block(x_h2)
        pair = 0.5 * (self.pair_fusion(h1, h2) + self.pair_fusion(h2, h1))
        return self.backbone.forward_from_projection(main + self.phase_projection(pair))
