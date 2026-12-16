import logging

import pytest
import torch

from src.config import BiLSTMConfig, PhoBERTConfig
from src.paths import CONFIGS, MODELS
from src.utils import EvalMode, retry, timed, timer


def test_yaml_configs_match_trained_models():
    import json
    bl = BiLSTMConfig.from_yaml(CONFIGS / "bilstm.yaml")
    saved = json.loads((MODELS / "bilstm" / "config.json").read_text(encoding="utf-8"))
    assert all(getattr(bl, k) == v for k, v in saved.items() if hasattr(bl, k))
    pb = PhoBERTConfig.from_yaml(CONFIGS / "phobert.yaml")
    saved = json.loads((MODELS / "phobert" / "train_config.json").read_text(encoding="utf-8"))
    assert all(getattr(pb, k) == v for k, v in saved.items() if hasattr(pb, k))


@pytest.mark.parametrize("kwargs", [{"dropout": 1.5}, {"epochs": 0}, {"lr": 2}, {"num_classes": 3}])
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        BiLSTMConfig(**kwargs)


def test_config_yaml_roundtrip_and_strict(tmp_path):
    cfg = BiLSTMConfig(hidden=64)
    cfg.to_yaml(tmp_path / "c.yaml")
    assert BiLSTMConfig.from_yaml(tmp_path / "c.yaml") == cfg
    (tmp_path / "bad.yaml").write_text("hiden: 64\n", encoding="utf-8")   # gõ sai tên khóa
    with pytest.raises(KeyError):
        BiLSTMConfig.from_yaml(tmp_path / "bad.yaml")


def test_timer_decorator_keeps_metadata_and_records_time():
    @timer
    def add(a, b):
        """cộng"""
        return a + b

    assert add(2, 3) == 5
    assert add.__name__ == "add" and add.__doc__ == "cộng"
    assert add.last_elapsed >= 0


def test_retry_decorator():
    calls = []

    @retry(times=3, exceptions=(ConnectionError,), delay=0)
    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError
        return "ok"

    assert flaky() == "ok" and len(calls) == 3

    @retry(times=3, exceptions=(ConnectionError,), delay=0)
    def missing():
        calls.append(1)
        raise FileNotFoundError

    calls.clear()
    with pytest.raises(FileNotFoundError):
        missing()
    assert len(calls) == 1          # lỗi không nằm trong danh sách thì không thử lại


def test_timed_context_manager(caplog):
    with caplog.at_level(logging.INFO, logger="vsfc"):
        with timed("khối thử") as info:
            sum(range(1000))
    assert info["elapsed"] >= 0 and "khối thử" in caplog.text


def test_eval_mode_restores_state_even_on_error():
    model = torch.nn.Linear(2, 2)
    model.train()
    with EvalMode(model) as m:
        assert not m.training and not torch.is_grad_enabled()
    assert model.training and torch.is_grad_enabled()
    with pytest.raises(RuntimeError):
        with EvalMode(model):
            raise RuntimeError("lỗi giữa chừng")
    assert model.training and torch.is_grad_enabled()
