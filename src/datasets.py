"""Dataset và hàm gom lô cho BiLSTM."""
from __future__ import annotations

from functools import partial
from typing import Iterable, Iterator, Sequence, TypeVar

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .preprocessing.vocab import Vocab

T = TypeVar("T")
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class TextDataset(Dataset):
    """Mã hóa sẵn câu thành chỉ số khi khởi tạo, nên mỗi epoch chỉ việc lấy ra."""

    def __init__(self, segmented: Sequence[str], labels: Sequence[int], vocab: Vocab, max_len: int) -> None:
        if len(segmented) != len(labels):
            raise ValueError("số câu và số nhãn không khớp")
        self.x = [vocab.encode(s, max_len) for s in segmented]
        self.y = list(labels)

    @classmethod
    def from_frame(cls, df: pd.DataFrame, vocab: Vocab, max_len: int) -> "TextDataset":
        return cls(df["seg"].tolist(), df["label"].tolist(), vocab, max_len)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[list[int], int]:
        return self.x[i], self.y[i]


def collate(batch: Sequence[tuple[list[int], int]], pad_idx: int = 0) -> Batch:
    """Đệm các câu trong lô đến độ dài câu dài nhất của lô."""
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    x = torch.full((len(xs), int(lengths.max())), pad_idx, dtype=torch.long)
    for i, s in enumerate(xs):
        x[i, : len(s)] = torch.tensor(s)
    return x, lengths, torch.tensor(ys)


def make_loader(ds: TextDataset, batch_size: int, pad_idx: int, shuffle: bool = False) -> DataLoader:
    # partial "đóng băng" tham số pad_idx, cho ra hàm một đối số đúng dạng DataLoader cần
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=partial(collate, pad_idx=pad_idx))


def batched(items: Iterable[T], size: int) -> Iterator[list[T]]:
    """Generator chia một iterable bất kỳ (kể cả file rất dài) thành từng lô."""
    if size <= 0:
        raise ValueError("size phải dương")
    batch: list[T] = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch
