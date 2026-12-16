"""Mô hình BiLSTM phân loại câu."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..config import BiLSTMConfig
from ..preprocessing.vocab import Vocab


class BiLSTMClassifier(nn.Module):
    """Embedding -> BiLSTM -> mean + max pooling có mặt nạ -> Linear."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden: int, layers: int, dropout: float,
                 num_classes: int, pad_idx: int = 0, **_: object) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 4, num_classes)

    @classmethod
    def from_config(cls, cfg: BiLSTMConfig, vocab: Vocab) -> "BiLSTMClassifier":
        return cls(len(vocab), pad_idx=vocab.pad_idx, **cfg.to_dict())

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        e = self.drop(self.emb(x))
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != self.pad_idx).unsqueeze(-1)
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = out.masked_fill(~mask, -1e4).max(1).values
        return self.fc(self.drop(torch.cat([mean, mx], dim=1)))

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_bilstm(model_dir: str | Path, device: torch.device | str = "cpu") -> tuple[BiLSTMClassifier, Vocab, BiLSTMConfig]:
    """Nạp mô hình đã huấn luyện từ thư mục gồm model.pt, vocab.json, config.json."""
    model_dir = Path(model_dir)
    for name in ("model.pt", "vocab.json", "config.json"):
        if not (model_dir / name).exists():
            raise FileNotFoundError(f"không thấy {name} trong {model_dir}")
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = BiLSTMConfig.from_dict(raw_cfg)
    vocab = Vocab.load(model_dir / "vocab.json")
    model = BiLSTMClassifier.from_config(cfg, vocab)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location=device))
    return model.to(device).eval(), vocab, cfg
