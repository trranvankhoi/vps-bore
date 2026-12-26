# Hướng dẫn chạy trên Kaggle

Dự án AI nói chuyện tiếng Việt từ đầu (~20M tham số), chuẩn bị sẵn sàng upload lên Kaggle.

## 1. Chuẩn bị file upload

Tải lên Kaggle Notebook các file sau:
- `data_gen.py` - Sinh corpus tiếng Việt
- `tokenizer.py` - BPE tokenizer từ đầu
- `model.py` - Kiến trúc Transformer từ đầu
- `train.py` - Vòng lặp train
- `config.py` - Cấu hình
- `requirements.txt` - Thư viện cần cài

## 2. Cách chạy trên Kaggle Notebook

### Bước 1: Tạo Notebook mới
- Vào [kaggle.com/code](https://www.kaggle.com/code)
- Chọn **New Notebook**
- Trong mục **Accelerator**, chọn **GPU** (Tesla P100 hoặc T4)
- Trong mục **Internet**, bật **On** (nếu cần cài thêm thư viện)

### Bước 2: Upload file
- Kéo thả tất cả file `.py` vào bảng bên trái của Notebook
- Hoặc upload ZIP chứa toàn bộ thư mục

### Bước 3: Cài thư viện
Trong Notebook, chạy cell đầu tiên:
```python
!pip install -r requirements.txt
```

### Bước 4: Chạy dữ liệu và train
```python
from data_gen import generate_corpus
from train import train_model

# Tạo corpus 100.000 câu
generate_corpus(100000)

# Train mô hình
train_model("data/corpus.txt")
```

### Bước 5: Download model sau khi train
Sau khi train xong, bạn sẽ có file:
- `saved_model/model.pt` - Trọng số mô hình
- `saved_model/vocab.json` - Từ vựng
- `saved_model/merges.txt` - Quy tắc gộp BPE

**Quan trọng:** Thư mục `/kaggle/working/` bị xóa khi session kết thúc. Hãy download file `.pt` và `.json` về máy cá nhân ngay sau khi train xong.

### Bước 6: Chat thử (tùy chọn)
Bạn có thể tạo Notebook mới trên Kaggle để load model và chat:
```python
from infer import load_model_and_tokenizer, chat

model, tokenizer = load_model_and_tokenizer()
chat(model, tokenizer)
```

Hoặc tải model về máy và chạy cục bộ:
```bash
python infer.py
```

## 3. Lưu ý khi chạy trên Kaggle

| Vấn đề | Giải pháp |
|--------|-----------|
| Session hết hạn sau 9 giờ | Chia thành nhiều session, lưu checkpoint thường xuyên |
| Hết RAM/VRAM | Giảm `BATCH_SIZE` trong `config.py` (ví dụ: 8 hoặc 4) |
| Muốn train lâu hơn | Tăng `EPOCHS` trong `config.py`, nhưng lưu checkpoint thường xuyên |
| Không có GPU | Chuyển sang chế độ CPU (chậm hơn, vẫn chạy được) |

## 4. Cấu trúc file trên Kaggle

```
/kaggle/working/
├── data_gen.py
├── tokenizer.py
├── model.py
├── train.py
├── config.py
├── requirements.txt
├── data/
│   └── corpus.txt          (tự sinh trong notebook)
└── saved_model/
    ├── model.pt
    ├── vocab.json
    └── merges.txt
```

## 5. Tùy chỉnh mô hình

Mở `config.py` để thay đổi:
- `VOCAB_SIZE`: Kích thước từ vựng (mặc định 15000)
- `EMBED_DIM`: Kích thước embedding (mặc định 512)
- `NUM_LAYERS`: Số lớp Transformer (mặc định 6)
- `NUM_HEADS`: Số đầu attention (mặc định 8)
- `FF_DIM`: Kích thước feed-forward (mặc định 2048)
- `EPOCHS`: Số epochs train (mặc định 5)
- `BATCH_SIZE`: Kích thước batch (mặc định 16)

Mô hình mặc định có khoảng 20-27 triệu tham số, phù hợp để chạy thử trên GPU miễn phí của Kaggle.
