"""
Chuong trinh chat tuong tac voi mo hinh da train (tu dau)
"""

import os
import torch
from config import (
    DEVICE,
    MODEL_PATH,
    VOCAB_PATH,
    MERGES_PATH,
    MAX_LEN,
    EMBED_DIM,
    NUM_LAYERS,
    NUM_HEADS,
    FF_DIM,
)
from tokenizer import BPETokenizer
from model import VietnameseTransformerLM


def _strip_module_prefix(state_dict):
    """Bo tien to 'module.' neu state_dict duoc luu tu DataParallel."""
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        new_state_dict[name] = v
    return new_state_dict


def load_model_and_tokenizer(model_path=MODEL_PATH, vocab_path=VOCAB_PATH, merges_path=MERGES_PATH):
    """Tai model va tokenizer da luu."""
    for path, name in [(vocab_path, "vocab"), (merges_path, "merges"), (model_path, "model")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Khong tim thay file {name}: {path}")

    tokenizer = BPETokenizer.load(vocab_path, merges_path)
    vocab_size = len(tokenizer) if hasattr(tokenizer, "__len__") else len(tokenizer.vocab)

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        ckpt_cfg = checkpoint.get("config", {})
    else:
        state_dict = checkpoint
        ckpt_cfg = {}

    embed_dim = ckpt_cfg.get("embed_dim", EMBED_DIM)
    num_layers = ckpt_cfg.get("num_layers", NUM_LAYERS)
    num_heads = ckpt_cfg.get("num_heads", NUM_HEADS)
    ff_dim = ckpt_cfg.get("ff_dim", FF_DIM)
    max_len = ckpt_cfg.get("max_len", MAX_LEN)

    model = VietnameseTransformerLM(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        ff_dim=ff_dim,
        max_len=max_len,
        dropout=0.0,
    )
    model.to(DEVICE)

    state_dict = _strip_module_prefix(state_dict)
    model.load_state_dict(state_dict)

    model.eval()
    print("Model va tokenizer da tai xong.")
    return model, tokenizer


def generate_text(
    model,
    tokenizer,
    prompt,
    max_new_tokens=50,
    temperature=0.8,
    top_k=50,
    only_new=False,
):
    """Sinh van ban tiep noi tu prompt."""
    model.eval()

    bos_id = tokenizer.vocab.get("<bos>")
    eos_id = tokenizer.vocab.get("<eos>")
    max_len = getattr(model, "max_len", MAX_LEN)

    input_ids = tokenizer.encode(prompt)
    if bos_id is not None:
        input_ids = [bos_id] + input_ids

    if not input_ids:
        raise ValueError("Prompt rong va tokenizer khong co token <bos>.")

    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)
    new_tokens = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if input_tensor.size(1) > max_len:
                input_tensor = input_tensor[:, -max_len:]

            logits = model(input_tensor)
            next_token_logits = logits[0, -1, :]

            if temperature <= 0:
                next_token = torch.argmax(next_token_logits, dim=-1).item()
            else:
                next_token_logits = next_token_logits / temperature

                if top_k is not None and top_k > 0:
                    k = min(top_k, next_token_logits.size(-1))
                    values, indices = torch.topk(next_token_logits, k)
                    filtered_logits = torch.full_like(next_token_logits, float("-inf"))
                    filtered_logits[indices] = values
                    next_token_logits = filtered_logits

                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()

            new_tokens.append(next_token)
            if eos_id is not None and next_token == eos_id:
                break

            next_tensor = torch.tensor([[next_token]], dtype=torch.long, device=DEVICE)
            input_tensor = torch.cat([input_tensor, next_tensor], dim=1)

    output_ids = new_tokens if only_new else (input_ids + new_tokens)
    return tokenizer.decode(output_ids)


def chat(model, tokenizer):
    """Vong lap chat tuong tac."""
    print("\n=== AI NOI CHUYEN TIENG VIET (tu dau) ===")
    print("Nhap 'exit' hoac 'quit' de thoat.")
    print("Nhap 'clear' de xoa man hinh/bat dau luot moi.\n")

    while True:
        try:
            user_input = input("Ban: ").strip()
            if user_input.lower() in ("exit", "quit"):
                print("Tam biet!")
                break
            if user_input.lower() == "clear":
                print("--- Da lam moi ---\n")
                continue
            if not user_input:
                continue

            response = generate_text(model, tokenizer, user_input, only_new=True)
            print(f"AI: {response}\n")

        except KeyboardInterrupt:
            print("\nTam biet!")
            break
        except Exception as e:
            print(f"Loi: {e}")


if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()
    chat(model, tokenizer)
