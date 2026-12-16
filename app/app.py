"""Demo Streamlit: đánh giá cảm xúc phản hồi sinh viên (tích cực / tiêu cực).
Chạy từ thư mục gốc của dự án:  streamlit run app/app.py
"""
import io
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from underthesea import word_tokenize

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
LABELS = ["Tiêu cực", "Tích cực"]
MAX_LEN = 64

TONE_MAP = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
TONE_RE = re.compile(r"(?<!q)(" + "|".join(TONE_MAP) + r")(?=\W|$)")


def clean_text(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = re.sub(r"<[^>]+>|https?://\S+|www\.\S+", " ", s)
    s = TONE_RE.sub(lambda m: TONE_MAP[m.group(1)], s)
    s = re.sub(r"wzjwz\d+", "wzjwz", s)
    s = re.sub(r"([!?.,])\1+", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def segment(s):
    return word_tokenize(s, format="text")


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden, layers, dropout, num_classes, pad_idx=0, **_):
        super().__init__()
        self.pad_idx = pad_idx
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 4, num_classes)

    def forward(self, x, lengths):
        e = self.drop(self.emb(x))
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != self.pad_idx).unsqueeze(-1)
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = out.masked_fill(~mask, -1e4).max(1).values
        return self.fc(self.drop(torch.cat([mean, mx], dim=1)))


@st.cache_resource
def load_bilstm():
    d = MODELS / "bilstm"
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    model = BiLSTMClassifier(len(vocab), **{k: v for k, v in cfg.items() if k != "vocab_size"})
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    model.eval()
    unk = vocab["<unk>"]

    def predict(segs):
        ids = [([vocab.get(t, unk) for t in s.split()][:MAX_LEN] or [unk]) for s in segs]
        lengths = torch.tensor([len(i) for i in ids])
        x = torch.full((len(ids), int(lengths.max())), cfg["pad_idx"], dtype=torch.long)
        for i, s in enumerate(ids):
            x[i, :len(s)] = torch.tensor(s)
        with torch.no_grad():
            return torch.softmax(model(x, lengths), -1)[:, 1].tolist()
    return predict


@st.cache_resource
def load_phobert():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    d = MODELS / "phobert"
    tok = AutoTokenizer.from_pretrained(d, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(d)
    model.eval()

    def predict(segs):
        probs = []
        for i in range(0, len(segs), 32):
            enc = tok(segs[i:i + 32], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            with torch.no_grad():
                probs += torch.softmax(model(**enc).logits, -1)[:, 1].tolist()
        return probs
    return predict


AVAILABLE = {}
if (MODELS / "phobert" / "config.json").exists():
    AVAILABLE["PhoBERT"] = load_phobert
if (MODELS / "bilstm" / "model.pt").exists():
    AVAILABLE["BiLSTM"] = load_bilstm


def run(sentences, model_name):
    sentences = [s for s in (str(x).strip() for x in sentences) if s]
    segs = [segment(clean_text(s)) for s in sentences]
    probs = AVAILABLE[model_name]()(segs)
    return pd.DataFrame({
        "Câu": sentences,
        "Kết quả": [LABELS[int(p >= 0.5)] for p in probs],
        "Độ tin cậy (%)": [round(max(p, 1 - p) * 100, 1) for p in probs],
        "P(tích cực)": [round(p, 4) for p in probs],
    })


TEXT_COLS = ("sentence", "text", "câu", "cau", "feedback", "noi_dung", "nội dung")
DATE_COLS = ("date", "ngày", "ngay", "time", "timestamp", "thời gian", "thoi_gian")
DATE_PATTERNS = [
    (r"(\d{4})[-_.](\d{1,2})[-_.](\d{1,2})", "ymd"),
    (r"(\d{1,2})[-_.](\d{1,2})[-_.](\d{4})", "dmy"),
    (r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)", "ymd"),
]


def date_from_name(name):
    for pat, order in DATE_PATTERNS:
        m = re.search(pat, name)
        if m:
            a, b, c = map(int, m.groups())
            y, mo, d = (a, b, c) if order == "ymd" else (c, b, a)
            try:
                return pd.Timestamp(year=y, month=mo, day=d).date()
            except ValueError:
                pass
    return None


def read_upload(f):
    """Trả về DataFrame gồm cột Câu, Ngày, File."""
    raw = f.getvalue().decode("utf-8-sig", errors="replace")
    file_date = date_from_name(f.name)
    if f.name.lower().endswith(".csv"):
        df = pd.read_csv(io.StringIO(raw), keep_default_na=False)
        cols = {str(c).strip().lower(): c for c in df.columns}
        text_col = next((cols[c] for c in TEXT_COLS if c in cols), df.columns[0])
        date_col = next((cols[c] for c in DATE_COLS if c in cols), None)
        out = pd.DataFrame({"Câu": df[text_col].astype(str)})
        if date_col is not None:
            out["Ngày"] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True).dt.date
            out["Ngày"] = out["Ngày"].where(out["Ngày"].notna(), file_date)
        else:
            out["Ngày"] = file_date
    else:
        out = pd.DataFrame({"Câu": raw.splitlines()})
        out["Ngày"] = file_date
    out["File"] = f.name
    out = out[out["Câu"].str.strip() != ""]
    out["Ngày"] = out["Ngày"].apply(lambda d: d.strftime("%Y-%m-%d") if pd.notna(d) and d else "Không rõ ngày")
    return out


st.set_page_config(page_title="Đánh giá cảm xúc phản hồi sinh viên", layout="wide")
st.title("Đánh giá cảm xúc phản hồi sinh viên")
st.caption("UIT-VSFC · BiLSTM vs PhoBERT · Tích cực / Tiêu cực")

if not AVAILABLE:
    st.error("Chưa có mô hình trong thư mục models/. Hãy chạy notebook 03 và 04 trước.")
    st.stop()

model_name = st.sidebar.radio("Mô hình", list(AVAILABLE))
metrics_file = ROOT / "results" / f"metrics_{model_name.lower()}.json"
if metrics_file.exists():
    m = json.loads(metrics_file.read_text(encoding="utf-8"))
    st.sidebar.metric("Test accuracy", f"{m['test_acc']:.2%}")
    st.sidebar.metric("Test macro-F1", f"{m['test_macro_f1']:.2%}")

left, right = st.columns(2)

with left:
    st.subheader("1. Dữ liệu của người cần đánh giá")
    uploaded = st.file_uploader(
        "Tải một hoặc nhiều file (.txt mỗi dòng một câu, .csv có cột sentence)",
        type=["txt", "csv"], accept_multiple_files=True)
    st.caption("Ngày lấy từ cột date/ngày trong CSV, nếu không có thì lấy từ tên file, ví dụ feedback_2026-12-01.csv.")
    if st.button("Đánh giá dữ liệu", type="primary"):
        if not uploaded:
            st.warning("Hãy tải file lên trước.")
        else:
            data = pd.concat([read_upload(f) for f in uploaded], ignore_index=True)
            if data.empty:
                st.warning("Các file không có câu nào để đánh giá.")
            else:
                with st.spinner("Đang đánh giá..."):
                    res = run(data["Câu"].tolist(), model_name)
                res.insert(0, "File", data["File"].values)
                res.insert(0, "Ngày", data["Ngày"].values)
                st.session_state["result"] = res

    if "result" in st.session_state:
        res = st.session_state["result"]
        n_pos = int((res["Kết quả"] == "Tích cực").sum())
        mean_pos = res["P(tích cực)"].mean()
        overall = "Tích cực" if mean_pos >= 0.5 else "Tiêu cực"
        c1, c2, c3 = st.columns(3)
        c1.metric("Số câu", len(res))
        c2.metric("Tích cực", n_pos)
        c3.metric("Tiêu cực", len(res) - n_pos)
        box = st.success if overall == "Tích cực" else st.error
        box(f"Đánh giá chung: {overall} (P(tích cực) trung bình = {mean_pos:.2%})")

        st.markdown("**Theo ngày**")
        by_day = (res.assign(pos=res["Kết quả"].eq("Tích cực"))
                     .groupby("Ngày")
                     .agg(**{"Số câu": ("Câu", "size"), "Tích cực": ("pos", "sum"),
                             "P(tích cực) TB": ("P(tích cực)", "mean")})
                     .reset_index().sort_values("Ngày"))
        by_day["Tiêu cực"] = by_day["Số câu"] - by_day["Tích cực"]
        by_day["Tỉ lệ tích cực (%)"] = (by_day["Tích cực"] / by_day["Số câu"] * 100).round(1)
        by_day["Đánh giá"] = by_day["P(tích cực) TB"].map(lambda p: "Tích cực" if p >= 0.5 else "Tiêu cực")
        by_day["P(tích cực) TB"] = by_day["P(tích cực) TB"].round(4)
        st.dataframe(by_day[["Ngày", "Số câu", "Tích cực", "Tiêu cực", "Tỉ lệ tích cực (%)", "Đánh giá"]],
                     width="stretch", hide_index=True)
        if by_day["Ngày"].nunique() > 1:
            st.bar_chart(by_day.set_index("Ngày")[["Tích cực", "Tiêu cực"]], color=["#2e7d32", "#c62828"])

        days = ["Tất cả"] + by_day["Ngày"].tolist()
        pick = st.selectbox("Xem chi tiết ngày", days)
        detail = res if pick == "Tất cả" else res[res["Ngày"] == pick]
        st.dataframe(detail, width="stretch", hide_index=True)
        st.download_button("Tải kết quả (CSV)", res.to_csv(index=False).encode("utf-8-sig"),
                           "ket_qua_danh_gia.csv", "text/csv")

with right:
    st.subheader("2. Đánh giá một câu")
    sentence = st.text_input("Nhập câu cần đánh giá", placeholder="giảng viên dạy dễ hiểu")
    if st.button("Đánh giá câu"):
        if not sentence.strip():
            st.warning("Hãy nhập một câu.")
        else:
            r = run([sentence], model_name).iloc[0]
            box = st.success if r["Kết quả"] == "Tích cực" else st.error
            box(f"Câu này là: **{r['Kết quả']}** (độ tin cậy {r['Độ tin cậy (%)']}%)")
