"""
 POMO model for the PRP-SS routing problem.

 Interface (exactly as expected by train_pomo.py):
     model = PRPSSModel(num_cells, embedding_dim, head_num, ...)
     model.pre_forward(reset_state)                  # reset_state = ResetState() (empty)
     selected, prob, entropy = model(state)          # state = StepState
     model.params.eval_type = "softmax" | "greedy"

 Input per step (StepState):
     flags:       (B, K, num_cells)  float  – occupied cells in the current aisle
     legal_mask:  (B, K, 16)         bool   – allowed actions

 Output per step:
     selected:    (B, K)  long   – action index 0..15
     prob:        (B, K)  float  – probability of the selected action
     entropy:     scalar  float  – mean entropy (for regularization)

 Architecture:
 1. Cell Embedding: Linear(num_cells, embedding_dim)
    → encodes the current aisle state as a vector
 2. Transformer Encoder (encoder_layer_num layers)
    → self-attention across embedding_dim
    → learns which cell patterns imply which routing strategy
 3. Action Head: Linear(embedding_dim, 16) → logit_clipping → softmax + mask
    → outputs probabilities for all 16 actions

"""

from __future__ import annotations
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# Params (accessed via model.params.eval_type by train_pomo.py)

@dataclass
class PRPSSModelParams:
    eval_type: str = "softmax"   


# Encoder Layer  (identical to TSPModel EncoderLayer)

class EncoderLayer(nn.Module):
    def __init__(self, embedding_dim: int, head_num: int, ff_hidden_dim: int, dropout: float):
        super().__init__()
        qkv_dim = embedding_dim // head_num

        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.combine = nn.Linear(head_num * qkv_dim, embedding_dim)

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.ff = nn.Sequential(
            nn.Linear(embedding_dim, ff_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden_dim, embedding_dim),
        )
        self.drop = nn.Dropout(dropout)
        self.head_num = head_num
        self.qkv_dim  = qkv_dim

    def forward(self, x):
        # x: (N, seq_len, D)  – here seq_len=1 (single gang vector)
        B, S, D = x.shape
        H, dk = self.head_num, self.qkv_dim

        def reshape(t):
            return t.reshape(B, S, H, dk).transpose(1, 2)  # (B, H, S, dk)

        q = reshape(self.Wq(x))
        k = reshape(self.Wk(x))
        v = reshape(self.Wv(x))

        score  = torch.matmul(q, k.transpose(2, 3)) / (dk ** 0.5)  # (B,H,S,S)
        w = F.softmax(score, dim=3)
        out = torch.matmul(w, v)                                  # (B,H,S,dk)
        out = out.transpose(1, 2).reshape(B, S, H * dk)
        out = self.combine(out)

        x = self.norm1(x + self.drop(out))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


# Main Model

class PRPSSModel(nn.Module):
    """
    POMO model for PRP-SS routing.
    Learns which of the 16 routing actions to take per aisle,
    given the cell occupancy flags of that aisle.
    """

    def __init__(
        self,
        num_cells: int,
        embedding_dim: int = 128,
        head_num: int = 8,
        encoder_layer_num: int  = 3,
        ff_hidden_dim: int = 512,
        dropout: float = 0.1,
        logit_clipping: float = 10.0,
        eval_type: str = "softmax",
    ):
        super().__init__()

        # Accessible as model.params.eval_type (train_pomo.py requirement)
        self.params = PRPSSModelParams(eval_type=eval_type)

        self.logit_clipping = logit_clipping
        self.embedding_dim  = embedding_dim

        # 1. Cell flags → embedding vector
        #    Input: (B*K, num_cells)  →  (B*K, 1, embedding_dim)
        self.cell_embedding = nn.Linear(num_cells, embedding_dim)

        # 2. Transformer encoder
        self.encoder = nn.ModuleList([
            EncoderLayer(embedding_dim, head_num, ff_hidden_dim, dropout)
            for _ in range(encoder_layer_num)
        ])

        # 3. Action head: embedding → 16 logits
        self.action_head = nn.Linear(embedding_dim, 16)

    # ------------------------------------------------------------------
    def pre_forward(self, reset_state):
        """
        Called once per batch before rollout.
        reset_state = ResetState() is empty → nothing to encode globally.
        """
        pass  # no global encoding needed for per-aisle decisions

    # ------------------------------------------------------------------
    def forward(self, state):
        """
        state.flags:      (B, K, num_cells)
        state.legal_mask: (B, K, 16)  bool  True=legal

        Returns:
            selected: (B, K)  long
            prob:     (B, K)  float
            entropy:  scalar  float
        """
        B, K, C = state.flags.shape

        # ── Flatten batch×pomo for efficient processing ───────────────
        x = state.flags.reshape(B * K, C)            # (B*K, num_cells)

        # ── Cell embedding ────────────────────────────────────────────
        x = self.cell_embedding(x)                   # (B*K, D)
        x = x.unsqueeze(1)                           # (B*K, 1, D)  seq_len=1

        # ── Transformer encoder ───────────────────────────────────────
        for layer in self.encoder:
            x = layer(x)                             # (B*K, 1, D)

        x = x.squeeze(1)                             # (B*K, D)

        # ── Action logits ─────────────────────────────────────────────
        logits = self.action_head(x)                 # (B*K, 16)
        logits = self.logit_clipping * torch.tanh(logits / self.logit_clipping)

        # ── Apply legal mask (-inf for illegal actions) ───────────────
        mask = state.legal_mask.reshape(B * K, 16)           # (B*K, 16)
        ninf = torch.full_like(logits, float('-inf'))
        logits = torch.where(mask, logits, ninf)               # mask illegal

        # ── Probabilities ─────────────────────────────────────────────
        # Guard: if ALL actions are masked (all -inf), softmax gives nan.
        # Fall back to uniform over legal actions; if none legal, allow all.
        all_masked = (~mask).all(dim=1, keepdim=True)          # (B*K, 1)
        safe_logits = torch.where(all_masked.expand_as(logits),
                                  torch.zeros_like(logits), logits)
        probs = F.softmax(safe_logits, dim=1)                   # (B*K, 16)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0)
        row_sum = probs.sum(dim=1, keepdim=True).clamp(min=1e-12)
        probs = probs / row_sum
        probs = probs.reshape(B, K, 16)

        # ── Entropy (for regularisation in train_pomo.py) ─────────────
        # train_pomo.py does: torch.stack(ent_steps, dim=2).mean()
        # so entropy must be shape (B, K) – one value per rollout per instance
        safe_p  = probs.clamp(min=1e-12)
        entropy = -(safe_p * safe_p.log()).sum(dim=2)          # (B, K)

        # ── Sample or greedy ──────────────────────────────────────────
        BATCH_IDX = torch.arange(B, device=probs.device)[:, None].expand(B, K)
        POMO_IDX = torch.arange(K, device=probs.device)[None, :].expand(B, K)

        if self.training or self.params.eval_type == "softmax":
            # Safe multinomial: clamp to avoid any residual numerical issues
            p_flat = probs.reshape(B * K, 16).clamp(min=0)
            p_flat = p_flat / p_flat.sum(dim=1, keepdim=True).clamp(min=1e-12)
            selected = p_flat.multinomial(1).squeeze(1).reshape(B, K)  # (B, K)
        else:
            selected = probs.argmax(dim=2)                              # (B, K)

        prob = probs[BATCH_IDX, POMO_IDX, selected]                     # (B, K)

        return selected, prob, entropy
