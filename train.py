"""
Vong lap train mo hinh ngon ngu tieng Viet (tu dau)
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from config import (
    DEVICE, BATCH_SIZE, LEARNING_RATE, EPOCHS, GRADIENT_ACCUMULATION_STEPS,
    SAVE_EVERY, LOG_EVERY, MODEL_PATH, VOCAB_PATH, MERGES_PATH, MAX_LEN
)
from tokenizer import BPETokenizer
from model import create_model


class TextDataset(Dataset):
    def __init__(self, tokenizer, texts, max_len=MAX_LEN):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.examples = []

        for text in texts:
            ids = tokenizer.encode(text)
            ids = [tokenizer.vocab["<bos>"]] + ids + [tokenizer.vocab["<eos>"]]
            if len(ids) > max_len:
                ids = ids[:max_len]
            if len(ids) < max_len:
                ids = ids + [tokenizer.vocab["<pad>"]] * (max_len - len(ids))
            self.examples.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def load_corpus(path):
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(line)
    return texts


def _get_model_state_dict(model):
    """Lay state_dict trong khi model co the duoc bao boi DataParallel."""
    if hasattr(model, "module"):
        return model.module.state_dict()
    return model.state_dict()


def train_model(corpus_path, epochs=EPOCHS, batch_size=BATCH_SIZE,
                lr=LEARNING_RATE, save_path=MODEL_PATH):
    print(f"Su dung thiet bi: {DEVICE}")

    print("Dang tai corpus...")
    texts = load_corpus(corpus_path)
    print(f"Co {len(texts)} cau trong corpus.")

    tokenizer = BPETokenizer()
    tokenizer.train(texts)
    tokenizer.save(VOCAB_PATH, MERGES_PATH)

    dataset = TextDataset(tokenizer, texts, max_len=MAX_LEN)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    model = create_model(vocab_size=len(tokenizer))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.vocab["<pad>"])

    model.train()
    global_step = 0
    best_loss = float("inf")

    print("Bat dau train...")
    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")

        for batch_idx, input_ids in enumerate(pbar):
            input_ids = input_ids.to(DEVICE)

            inputs = input_ids[:, :-1]
            targets = input_ids[:, 1:]

            logits = model(inputs)
            logits = logits.view(-1, logits.size(-1))
            targets = targets.reshape(-1)

            loss = criterion(logits, targets)
            loss = loss / GRADIENT_ACCUMULATION_STEPS

            loss.backward()

            if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

            total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
            num_batches += 1

            if global_step % LOG_EVERY == 0:
                avg_loss = total_loss / max(num_batches, 1)
                pbar.set_postfix({"loss": f"{avg_loss:.4f}", "step": global_step})

            if global_step % SAVE_EVERY == 0:
                torch.save({
                    "model_state_dict": _get_model_state_dict(model),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "step": global_step,
                    "loss": loss.item(),
                }, save_path)
                print(f"\n[Checkpoint] Da luu model tai step {global_step}")

        avg_epoch_loss = total_loss / max(num_batches, 1)
        print(f"Epoch {epoch + 1} hoan tat. Loss trung binh: {avg_epoch_loss:.4f}")

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            torch.save({
                "model_state_dict": _get_model_state_dict(model),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "loss": best_loss,
            }, save_path)
            print(f"[Best] Da luu model tot nhat tai epoch {epoch + 1}")

    torch.save({
        "model_state_dict": _get_model_state_dict(model),
        "tokenizer_vocab": tokenizer.vocab,
        "tokenizer_merges": tokenizer.merges,
    }, save_path)
    print(f"Hoan thanh train. Model luu tai: {save_path}")
    return model, tokenizer


if __name__ == "__main__":
    from config import CORPUS_PATH
    train_model(CORPUS_PATH)
