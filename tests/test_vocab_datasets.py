import pytest
import torch

from src.datasets import TextDataset, batched, collate
from src.preprocessing import Vocab


@pytest.fixture
def vocab():
    return Vocab.build(["thầy dạy hay", "thầy dạy chán", "dạy hay"], min_freq=2)


def test_vocab_order_and_special_tokens(vocab):
    # dạy (3 lần) > thầy, hay (2 lần, theo chữ cái); "chán" chỉ 1 lần nên bị loại
    assert list(vocab) == ["<pad>", "<unk>", "dạy", "hay", "thầy"]
    assert "chán" not in vocab and vocab["chán"] == vocab.unk_idx


def test_vocab_encode_truncates_and_handles_empty(vocab):
    assert vocab.encode("thầy dạy hay hay", max_len=2) == [vocab["thầy"], vocab["dạy"]]
    assert vocab.encode("") == [vocab.unk_idx]


def test_vocab_save_load_roundtrip(vocab, tmp_path):
    vocab.save(tmp_path / "v.json")
    assert Vocab.load(tmp_path / "v.json").stoi == vocab.stoi


def test_vocab_rejects_bad_special_tokens():
    with pytest.raises(ValueError):
        Vocab({"a": 0, "<pad>": 1, "<unk>": 2})


def test_collate_pads_to_longest_in_batch():
    x, lengths, y = collate([([5, 6, 7], 1), ([8], 0)], pad_idx=0)
    assert x.tolist() == [[5, 6, 7], [8, 0, 0]]
    assert lengths.tolist() == [3, 1] and y.tolist() == [1, 0]


def test_dataset_behaves_like_a_sequence(vocab):
    ds = TextDataset(["thầy dạy", "hay"], [1, 0], vocab, max_len=64)
    assert len(ds) == 2 and ds[1] == ([vocab["hay"]], 0)
    with pytest.raises(ValueError):
        TextDataset(["a"], [0, 1], vocab, max_len=64)


def test_batched_generator_is_lazy():
    def endless():
        i = 0
        while True:
            yield i
            i += 1

    gen = batched(endless(), 3)          # không treo dù nguồn vô hạn
    assert next(gen) == [0, 1, 2] and next(gen) == [3, 4, 5]
    assert list(batched(range(5), 2)) == [[0, 1], [2, 3], [4]]
    with pytest.raises(ValueError):
        next(batched([1], 0))
