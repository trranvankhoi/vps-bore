"""
Cấu hình dự án AI nói chuyện tiếng Việt (từ đầu, ~20M tham số)
"""

import os

# ==================== PATH ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
CORPUS_PATH = os.path.join(DATA_DIR, "corpus.txt")
VOCAB_PATH = os.path.join(MODEL_DIR, "vocab.json")
MERGES_PATH = os.path.join(MODEL_DIR, "merges.txt")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pt")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ==================== MODEL (~20M params) ====================
VOCAB_SIZE = 15000      # Kích thước từ vựng BPE
EMBED_DIM = 512         # Kích thước vector embedding
NUM_LAYERS = 6          # Số lớp Transformer Decoder
NUM_HEADS = 8           # Số đầu multi-head attention
FF_DIM = 2048           # Kích thước hidden của feed-forward
MAX_LEN = 512           # Độ dài chuỗi tối đa
DROPOUT = 0.1

# ==================== TRAINING ====================
BATCH_SIZE = 16
LEARNING_RATE = 3e-4
EPOCHS = 5
GRADIENT_ACCUMULATION_STEPS = 4  # Mô phỏng batch lớn hơn
SAVE_EVERY = 1000                 # Lưu checkpoint mỗi N step
LOG_EVERY = 100                   # Log mỗi N step

# ==================== TOKENIZER ====================
MIN_FREQ = 2          # Tần suất tối thiểu để giữ token trong vocab
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", "<mask>"]

# ==================== DEVICE ====================
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
