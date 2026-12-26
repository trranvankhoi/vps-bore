
import os
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm import tqdm
from config import (
    DEVICE, LEARNING_RATE, EPOCHS, SAVE_EVERY,
    MODEL_PATH, VOCAB_PATH, MERGES_PATH, MAX_LEN
)
from tokenizer import BPETokenizer
from model import create_model

# Cau hinh toi uu cho 2x T4 GPU
MAX_TOKENS_PER_BATCH = 12288   # Tong token toi da moi batch (tang len 16384 neu con du VRAM)
MAX_BATCH_SIZE = 512           # Gioi han so cau toi da trong 1 batch ngan
GRAD_ACCUM_STEPS = 2           # Tich luy 2 batch (~24k token / step cap nhat)
LOG_EVERY_STEPS = 20           # In loss moi N step


class TextDataset(Dataset):
    def __init__(self, tokenizer, texts, max_len=MAX_LEN):
        bos_id = tokenizer.vocab["<bos>"]
        eos_id = tokenizer.vocab["<eos>"]
        self.examples = []
        self.lengths = []

        for text in tqdm(texts, desc="Dang ma hoa corpus"):
            ids = [bos_id] + tokenizer.encode(text) + [eos_id]
            if len(ids) > max_len:
                ids = ids[:max_len]
            self.examples.append(ids)
            self.lengths.append(len(ids))

        sorted_lens = sorted(self.lengths)
        avg_len = sum(sorted_lens) / max(len(sorted_lens), 1)
        p95_len = sorted_lens[int(0.95 * (len(sorted_lens) - 1))] if sorted_lens else 0
        max_seen = sorted_lens[-1] if sorted_lens else 0
        print(f"Do dai cau (token): trung binh={avg_len:.1f}, p95={p95_len}, max={max_seen}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class TokenBucketBatchSampler(Sampler):
    """Gom cac cau dai gan nhau sao cho tong token (da pad boi so 8) ~ max_tokens."""
    def __init__(self, lengths, max_tokens=MAX_TOKENS_PER_BATCH,
                 max_batch_size=MAX_BATCH_SIZE, align_gpus=1):
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.max_batch_size = max_batch_size
        self.align_gpus = max(1, align_gpus)
        self._cached_batches = None

    def _build_batches(self):
        indices = list(range(len(self.lengths)))
        indices.sort(key=lambda i: self.lengths[i] + random.uniform(-2, 2))

        batches = []
        cur_batch = []
        cur_max_len = 0

        for idx in indices:
            seq_len = max(2, ((self.lengths[idx] + 7) // 8) * 8)
            new_max_len = max(cur_max_len, seq_len)
            new_size = len(cur_batch) + 1

            if cur_batch and (
                new_size * new_max_len > self.max_tokens
                or new_size > self.max_batch_size
            ):
                trim = len(cur_batch) % self.align_gpus
                if trim and len(cur_batch) > self.align_gpus:
                    leftover = cur_batch[-trim:]
                    batches.append(cur_batch[:-trim])
                    cur_batch = leftover
                    cur_max_len = max(max(2, ((self.lengths[i] + 7) // 8) * 8) for i in cur_batch)
                else:
                    if len(cur_batch) >= self.align_gpus:
                        batches.append(cur_batch)
                    cur_batch = []
                    cur_max_len = 0

                new_max_len = max(cur_max_len, seq_len)
                new_size = len(cur_batch) + 1

            if cur_batch and (
                new_size * new_max_len > self.max_tokens
                or new_size > self.max_batch_size
            ):
                if len(cur_batch) >= self.align_gpus:
                    batches.append(cur_batch)
                cur_batch = []
                cur_max_len = 0
                new_max_len = seq_len

            cur_batch.append(idx)
            cur_max_len = new_max_len

        if len(cur_batch) >= self.align_gpus:
            trim = len(cur_batch) % self.align_gpus
            if trim:
                cur_batch = cur_batch[:-trim]
            if cur_batch:
                batches.append(cur_batch)

        random.shuffle(batches)
        return batches

    def __iter__(self):
        batches = self._cached_batches if self._cached_batches is not None else self._build_batches()
        self._cached_batches = None
        yield from batches

    def __len__(self):
        self._cached_batches = self._build_batches()
        return len(self._cached_batches)


class DynamicPadCollator:
    def __init__(self, pad_id, max_len=MAX_LEN):
        self.pad_id = pad_id
        self.max_len = max_len

    def __call__(self, batch):
        seq_len = max(len(x) for x in batch)
        seq_len = max(2, ((seq_len + 7) // 8) * 8)
        seq_len = min(seq_len, self.max_len)
        pad_id = self.pad_id
        padded = [
            x[:seq_len] + [pad_id] * (seq_len - len(x))
            for x in batch
        ]
        return torch.tensor(padded, dtype=torch.long)


def load_corpus(path):
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(line)
    return texts


def _get_model_state_dict(model):
    if hasattr(model, "module"):
        return model.module.state_dict()
    return model.state_dict()


def train_model(corpus_path, epochs=EPOCHS, lr=LEARNING_RATE, save_path=MODEL_PATH):
    print(f"Su dung thiet bi: {DEVICE}")

    print("Dang tai corpus...")
    texts = load_corpus(corpus_path)
    print(f"Co {len(texts)} cau trong corpus.")

    if os.path.exists(VOCAB_PATH) and os.path.exists(MERGES_PATH):
        tokenizer = BPETokenizer.load(VOCAB_PATH, MERGES_PATH)
    else:
        tokenizer = BPETokenizer()
        tokenizer.train(texts)
        tokenizer.save(VOCAB_PATH, MERGES_PATH)

    dataset = TextDataset(tokenizer, texts, max_len=MAX_LEN)
    num_gpus = torch.cuda.device_count() if DEVICE.type == "cuda" else 1
    batch_sampler = TokenBucketBatchSampler(
        dataset.lengths,
        max_tokens=MAX_TOKENS_PER_BATCH,
        max_batch_size=MAX_BATCH_SIZE,
        align_gpus=num_gpus,
    )
    collator = DynamicPadCollator(tokenizer.vocab["<pad>"], max_len=MAX_LEN)

    num_workers = min(4, os.cpu_count() or 2)
    loader_kwargs = {
        "batch_sampler": batch_sampler,
        "collate_fn": collator,
        "num_workers": num_workers,
        "pin_memory": (DEVICE.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    dataloader = DataLoader(dataset, **loader_kwargs)

    model = create_model(vocab_size=len(tokenizer))
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=(DEVICE.type == "cuda"))
        print("Su dung AdamW(fused=True)")
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.vocab["<pad>"])
    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    best_loss = float("inf")
    last_logged_loss = float("inf")

    print(
        f"Bat dau train... (max_tokens={MAX_TOKENS_PER_BATCH}, "
        f"grad_accum={GRAD_ACCUM_STEPS}, fp16={use_amp}, workers={num_workers})"
    )

    for epoch in range(epochs):
        running_loss = torch.zeros(1, device=DEVICE)
        total_loss_val = 0.0
        batches_since_log = 0
        num_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")
        total_iter_batches = len(pbar)

        for batch_idx, input_ids in enumerate(pbar):
            input_ids = input_ids.to(DEVICE, non_blocking=True)
            inputs = input_ids[:, :-1]
            targets = input_ids[:, 1:]

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
                loss = loss / GRAD_ACCUM_STEPS

            scaler.scale(loss).backward()

            running_loss += loss.detach() * GRAD_ACCUM_STEPS
            batches_since_log += 1
            num_batches += 1

            is_update_step = (
                (batch_idx + 1) % GRAD_ACCUM_STEPS == 0
                or (batch_idx + 1) == total_iter_batches
            )
            if is_update_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % LOG_EVERY_STEPS == 0:
                    period_loss = running_loss.item()
                    total_loss_val += period_loss
                    avg_period = period_loss / max(batches_since_log, 1)
                    last_logged_loss = avg_period
                    pbar.set_postfix({
                        "loss": f"{avg_period:.4f}",
                        "step": global_step,
                        "bs": inputs.size(0),
                        "len": inputs.size(1),
                    })
                    running_loss.zero_()
                    batches_since_log = 0

                if global_step % SAVE_EVERY == 0:
                    ckpt_loss = (
                        running_loss.item() / max(batches_since_log, 1)
                        if batches_since_log > 0 else last_logged_loss
                    )
                    torch.save({
                        "model_state_dict": _get_model_state_dict(model),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "step": global_step,
                        "loss": ckpt_loss,
                    }, save_path)
                    print(f"\n[Checkpoint] Da luu model tai step {global_step}")

        if batches_since_log > 0:
            total_loss_val += running_loss.item()
            running_loss.zero_()

        avg_epoch_loss = total_loss_val / max(num_batches, 1)
        print(f"Epoch {epoch + 1} hoan tat. Loss trung binh: {avg_epoch_loss:.4f}")

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            torch.save({
                "model_state_dict": _get_model_state_dict(model),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "loss": best_loss,
                "tokenizer_vocab": tokenizer.vocab,
                "tokenizer_merges": tokenizer.merges,
            }, save_path)
            print(f"[Best] Da luu model tot nhat tai epoch {epoch + 1}")

    print(f"Hoan thanh train. Model luu tai: {save_path}")
    return model, tokenizer


if __name__ == "__main__":
    from config import CORPUS_PATH
    train_model(CORPUS_PATH)
