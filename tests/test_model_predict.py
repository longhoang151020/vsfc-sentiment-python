import json

import pandas as pd
import pytest
import torch

from src.config import BiLSTMConfig
from src.datasets import TextDataset, make_loader
from src.evaluate import run_epoch
from src.models import BiLSTMClassifier, load_bilstm
from src.paths import DATA_PROCESSED, DATA_RAW, MODELS, RESULTS
from src.predict import Predictor, main
from src.preprocessing import Vocab


def tiny_model():
    torch.manual_seed(0)
    vocab = Vocab({"<pad>": 0, "<unk>": 1, "a": 2, "b": 3})
    cfg = BiLSTMConfig(emb_dim=8, hidden=4, layers=1, dropout=0.0)
    return BiLSTMClassifier.from_config(cfg, vocab).eval()


def test_forward_output_shape():
    m = tiny_model()
    out = m(torch.tensor([[2, 3, 0], [3, 0, 0]]), torch.tensor([2, 1]))
    assert out.shape == (2, 2)


def test_padding_does_not_change_prediction():
    # mặt nạ phải bỏ qua phần đệm: cùng một câu, đệm nhiều hay ít thì kết quả như nhau
    m = tiny_model()
    short = m(torch.tensor([[2, 3]]), torch.tensor([2]))
    padded = m(torch.tensor([[2, 3, 0, 0, 0]]), torch.tensor([2]))
    assert torch.allclose(short, padded, atol=1e-6)


def test_predictor_registry_and_errors():
    assert {"bilstm", "phobert"} <= set(Predictor.registry)
    with pytest.raises(ValueError):
        Predictor.create("svm")


def test_cli_reports_missing_model_dir(tmp_path):
    assert main(["câu thử", "--model-dir", str(tmp_path)]) == 1


@pytest.mark.slow
def test_predictor_on_examples_from_notebook(capsys):
    p = Predictor.create("bilstm")
    preds = list(p.predict(["thầy dạy rất nhiệt tình và dễ hiểu", "phòng học nóng, máy chiếu hay bị hỏng",
                            "môn học quá khó, giảng viên dạy nhanh"]))
    assert [x.label for x in preds] == ["tích cực", "tiêu cực", "tiêu cực"]
    # notebook 03 in ra 0.99986, 0.99598, 0.99494
    assert [round(x.prob, 3) for x in preds] == [1.0, 0.996, 0.995]


@pytest.mark.slow
def test_bilstm_reproduces_saved_test_metrics():
    model, vocab, cfg = load_bilstm(MODELS / "bilstm")
    test = pd.read_csv(DATA_PROCESSED / "test.csv", keep_default_na=False)
    loader = make_loader(TextDataset.from_frame(test, vocab, cfg.max_len), 256, vocab.pad_idx)
    res = run_epoch(model, loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    saved = json.loads((RESULTS / "metrics_bilstm.json").read_text(encoding="utf-8"))
    assert res.acc == pytest.approx(saved["test_acc"], abs=1e-9)
    assert res.f1 == pytest.approx(saved["test_macro_f1"], abs=1e-9)


@pytest.mark.slow
@pytest.mark.skipif(not (DATA_RAW / "train.csv").exists(), reason="chưa có data/raw")
def test_pipeline_reproduces_processed_data():
    from src.preprocessing import pipeline

    result = pipeline.run(pipeline.read_raw())
    for split, df in result.data.items():
        saved = pd.read_csv(DATA_PROCESSED / f"{split}.csv", keep_default_na=False)
        pd.testing.assert_frame_equal(df.reset_index(drop=True), saved, check_dtype=False)
    assert result.vocab.stoi == Vocab.load(DATA_PROCESSED / "vocab.json").stoi
