"""Cấu hình siêu tham số bằng dataclass, đọc và ghi file YAML."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T", bound="BaseConfig")

LABELS: tuple[str, str] = ("tiêu cực", "tích cực")


@dataclass
class BaseConfig:
    max_len: int = 64
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 10
    patience: int = 3
    seed: int = 42
    num_classes: int = 2
    labels: list[str] = field(default_factory=lambda: list(LABELS))

    def __post_init__(self) -> None:
        # kiểm tra ngay khi tạo đối tượng, để lỗi cấu hình hiện ra sớm thay vì giữa lúc huấn luyện
        for name in ("max_len", "batch_size", "epochs", "patience", "num_classes"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} phải là số dương, nhận được {getattr(self, name)}")
        if not 0 < self.lr < 1:
            raise ValueError(f"lr phải nằm trong (0, 1), nhận được {self.lr}")
        if len(self.labels) != self.num_classes:
            raise ValueError("số nhãn trong labels phải bằng num_classes")

    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any], strict: bool = False) -> T:
        """Tạo cấu hình từ dict. Mặc định bỏ qua khóa lạ (ví dụ vocab_size lưu kèm trong
        config.json); với strict=True thì báo lỗi để bắt lỗi gõ sai tên trong file YAML."""
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if strict and unknown:
            raise KeyError(f"khóa lạ trong cấu hình: {sorted(unknown)}")
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_yaml(cls: type[T], path: str | Path) -> T:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f) or {}, strict=True)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, allow_unicode=True, sort_keys=False)


@dataclass
class BiLSTMConfig(BaseConfig):
    emb_dim: int = 200
    hidden: int = 128
    layers: int = 2
    dropout: float = 0.4
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 15
    min_freq: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0 <= self.dropout < 1:
            raise ValueError(f"dropout phải nằm trong [0, 1), nhận được {self.dropout}")


@dataclass
class PhoBERTConfig(BaseConfig):
    base_model: str = "vinai/phobert-base"
    max_len: int = 48
    batch_size: int = 32
    lr: float = 3e-5
    weight_decay: float = 0.01
    epochs: int = 2
    warmup_ratio: float = 0.1
    patience: int = 2
