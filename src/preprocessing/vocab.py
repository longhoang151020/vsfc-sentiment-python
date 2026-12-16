"""Từ điển cho BiLSTM."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

PAD, UNK = "<pad>", "<unk>"


class Vocab:
    """Ánh xạ từ <-> chỉ số. Chỉ số 0 là <pad>, 1 là <unk>.

    Lớp cài đặt các phương thức đặc biệt để dùng như một container của Python:
    len(v), "từ" in v, v["từ"], for tu in v.
    """

    def __init__(self, stoi: dict[str, int]) -> None:
        if stoi.get(PAD) != 0 or stoi.get(UNK) != 1:
            raise ValueError("từ điển phải có <pad> = 0 và <unk> = 1")
        self.stoi = stoi
        self.itos = sorted(stoi, key=stoi.__getitem__)

    @classmethod
    def build(cls, sentences: Iterable[str], min_freq: int = 2) -> "Vocab":
        """Xây từ các câu đã tách từ; từ phổ biến đứng trước, cùng tần suất thì xếp theo chữ cái."""
        counter = Counter(tok for s in sentences for tok in s.split())
        words = sorted((w for w, c in counter.items() if c >= min_freq), key=lambda w: (-counter[w], w))
        return cls({w: i for i, w in enumerate([PAD, UNK, *words])})

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.stoi, ensure_ascii=False), encoding="utf-8")

    @property
    def pad_idx(self) -> int:
        return self.stoi[PAD]

    @property
    def unk_idx(self) -> int:
        return self.stoi[UNK]

    def __len__(self) -> int:
        return len(self.stoi)

    def __contains__(self, token: object) -> bool:
        return token in self.stoi

    def __getitem__(self, token: str) -> int:
        return self.stoi.get(token, self.unk_idx)

    def __iter__(self) -> Iterator[str]:
        return iter(self.itos)

    def __repr__(self) -> str:
        return f"Vocab(size={len(self)})"

    def encode(self, segmented: str, max_len: int | None = None) -> list[int]:
        """Câu đã tách từ -> danh sách chỉ số, cắt tại max_len. Câu rỗng trả về [<unk>]."""
        ids = [self[t] for t in segmented.split()][:max_len]
        return ids or [self.unk_idx]

    def oov_rate(self, sentences: Iterable[str]) -> float:
        tokens = [t for s in sentences for t in s.split()]
        return sum(t not in self for t in tokens) / max(len(tokens), 1)
