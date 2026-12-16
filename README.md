# Phân loại cảm xúc phản hồi sinh viên (UIT-VSFC)

So sánh BiLSTM (huấn luyện từ đầu) và PhoBERT (tinh chỉnh) trên bộ dữ liệu UIT-VSFC, phân loại 2 lớp:
tiêu cực / tích cực (bỏ nhãn trung tính). Đồ án môn Lập trình Python nâng cao.

| Mô hình | Accuracy (test) | Macro-F1 (test) | Kích thước |
|---|---|---|---|
| BiLSTM  | 94,50% | 94,49% | 4,6 MB |
| PhoBERT | 97,30% | 97,29% | 515 MB |

## Cấu trúc

```
src/                         package Python dùng chung
  config.py                  cấu hình bằng dataclass, đọc/ghi YAML, kiểm tra giá trị
  utils.py                   logging, seed, decorator @timer/@retry, context manager timed/EvalMode
  paths.py                   đường dẫn tính từ vị trí package
  preprocessing/clean.py     làm sạch, tách từ, generator preprocess_many
  preprocessing/vocab.py     lớp Vocab (container: len, in, [], for)
  preprocessing/pipeline.py  data/raw -> data/processed (CLI)
  datasets.py                TextDataset, collate, generator batched
  models/                    BiLSTMClassifier, hàm nạp BiLSTM và PhoBERT
  evaluate.py                run_epoch, EpochResult, báo cáo độ đo
  train.py                   huấn luyện BiLSTM (CLI)
  predict.py                 dự đoán câu mới (CLI, lớp trừu tượng Predictor + registry)
configs/                     siêu tham số dạng YAML
tests/                       kiểm thử pytest
notebooks/                   01 EDA -> 05 so sánh, import code từ src/
scripts/                     tải dữ liệu, ghép trọng số PhoBERT
app/app.py                   demo Streamlit
results/                     bảng, hình, metrics
```

## Cài đặt

```bash
pip install -r requirements.txt
python scripts/download_data.py        # bỏ qua nếu đã có data/raw/*.csv
python scripts/model_parts.py merge    # ghép trọng số PhoBERT (chỉ cần khi dùng PhoBERT)
```

## Sử dụng

```bash
# dự đoán
python -m src.predict "thầy dạy rất nhiệt tình và dễ hiểu"
python -m src.predict --model phobert "phòng học nóng, máy chiếu hay hỏng"
python -m src.predict --file cau.txt --format csv > ket_qua.csv

# tiền xử lý và huấn luyện lại
python -m src.preprocessing.pipeline
python -m src.train --config configs/bilstm.yaml --out models/bilstm_moi

# kiểm thử
pytest -m "not slow"     # nhanh, không cần dữ liệu
pytest                   # đầy đủ: kiểm tra mô hình đã lưu cho lại đúng kết quả trong results/

# demo
streamlit run app/app.py
```

Notebook chạy theo thứ tự 01 -> 05. PhoBERT tải `vinai/phobert-base` từ Hugging Face; nếu đã có sẵn trên máy,
đặt vào `pretrained/phobert-base/` hoặc đặt biến môi trường `PHOBERT_PATH`. Trên Colab: tải cả thư mục dự án lên,
`%cd` vào `notebooks/`, chọn GPU rồi chạy 04.

`models/phobert/model.safetensors` (515 MB) được nén và chia thành `model.safetensors.gz.partXX` (< 100 MB)
do giới hạn của GitHub.
