"""
Cau hinh du an AI noi chuyen tieng Viet (tu dau, ~20M tham so)
"""

import os
import torch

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
VOCAB_SIZE = 15000      # Kich thuoc tu vung BPE
EMBED_DIM = 512         # Kich thuoc vector embedding
NUM_LAYERS = 6          # So lop Transformer Decoder
NUM_HEADS = 8           # So dau multi-head attention
FF_DIM = 2048           # Kich thuoc hidden cua feed-forward
MAX_LEN = 512           # Do dai chuoi toi da
DROPOUT = 0.1

# ==================== TRAINING ====================
BATCH_SIZE = 16
LEARNING_RATE = 3e-4
EPOCHS = 5
GRADIENT_ACCUMULATION_STEPS = 4  # Mo phong batch lon hon
SAVE_EVERY = 1000                 # Luu checkpoint moi N step
LOG_EVERY = 100                   # Log moi N step

# ==================== TOKENIZER ====================
MIN_FREQ = 2          # Tan suat toi thieu de giu token trong vocab
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", "<mask>"]

# ==================== DEVICE & MULTI-GPU ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"Phat hien {NUM_GPUS} GPU. Su dung thiet bi: {DEVICE}")
