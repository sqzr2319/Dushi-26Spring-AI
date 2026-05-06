import math

import torch
import torch.nn as nn


class TrmWorldModel(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64, num_layers: int = 1):
        super().__init__()
        nhead = 4 if hidden_dim % 4 == 0 else 1
        self.hidden_dim = hidden_dim
        self.state_proj = nn.Linear(state_dim, hidden_dim)
        self.action_proj = nn.Linear(action_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_proj = nn.Linear(hidden_dim, state_dim)

    def _build_causal_mask(self, seq_len: int, device: torch.device):
        return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)

    def _build_positional_encoding(self, seq_len: int, dim: int, device: torch.device):
        position = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / dim)
        )
        pe = torch.zeros(seq_len, dim, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        if dim % 2 == 1:
            pe[:, -1] = 0.0
        return pe

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        """
        state:  [B, T, state_dim]
        action: [B, T, action_dim]
        return: pred_next_state [B, T, state_dim]
        """
        batch_size, seq_len, _ = state.shape
        state_tokens = self.state_proj(state)
        action_tokens = self.action_proj(action)

        tokens = torch.empty(
            batch_size,
            seq_len * 2,
            self.hidden_dim,
            device=state.device,
            dtype=state_tokens.dtype,
        )
        tokens[:, 0::2] = state_tokens
        tokens[:, 1::2] = action_tokens

        pos = self._build_positional_encoding(tokens.shape[1], self.hidden_dim, state.device)
        tokens = tokens + pos.unsqueeze(0).to(tokens.dtype)
        mask = self._build_causal_mask(tokens.shape[1], state.device)
        hidden = self.transformer(tokens, mask=mask)
        pred_next_state = self.output_proj(hidden[:, 1::2])

        return pred_next_state
