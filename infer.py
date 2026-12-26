"""
Chuong trinh chat tuong tac voi mo hinh da train (tu dau)
"""

import torch
from config import DEVICE, MODEL_PATH, VOCAB_PATH, MERGES_PATH, MAX_LEN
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
    tokenizer = BPETokenizer.load(vocab_path, merges_path)

    model = VietnameseTransformerLM(
        vocab_size=len(tokenizer),
        embed_dim=512,
        num_layers=6,
        num_heads=8,
        ff_dim=2048,
        max_len=MAX_LEN,
        dropout=0.0,
    )
    model.to(DEVICE)

    checkpoint = torch.load(model_path, map_location=DEVICE)
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    # Bo tien to 'module.' neu can thiet
    state_dict = _strip_module_prefix(state_dict)
    model.load_state_dict(state_dict)

    model.eval()
    print("Model va tokenizer da tai xong.")
    return model, tokenizer


def generate_text(model, tokenizer, prompt, max_new_tokens=50, temperature=0.8, top_k=50):
    """Sinh van ban tiep noi tu prompt."""
    model.eval()

    input_ids = tokenizer.encode(prompt)
    if not input_ids:
        input_ids = [tokenizer.vocab["<bos>"]]
    input_ids = [tokenizer.vocab["<bos>"]] + input_ids
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)

    generated = input_ids.copy()

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if input_tensor.size(1) >= MAX_LEN:
                input_tensor = input_tensor[:, -MAX_LEN:]

            logits = model(input_tensor)
            next_token_logits = logits[0, -1, :] / temperature

            if top_k > 0:
                top_k = min(top_k, logits.size(-1))
                values, indices = torch.topk(next_token_logits, top_k)
                next_token_logits = torch.full_like(next_token_logits, float("-inf"))
                next_token_logits[indices] = values

            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()

            generated.append(next_token)
            input_tensor = torch.cat([input_tensor, torch.tensor([[next_token]], device=DEVICE)], dim=1)

            if next_token == tokenizer.vocab.get("<eos>"):
                break

    text = tokenizer.decode(generated)
    return text


def chat(model, tokenizer):
    """Vong lap chat tuong tac."""
    print("\n=== AI NOI CHUYEN TIENG VIET (tu dau) ===")
    print("Nhap 'exit' hoac 'quit' de thoat.")
    print("Nhap 'clear' de xoa lich su.\n")

    while True:
        try:
            user_input = input("Ban: ").strip()
            if user_input.lower() in ("exit", "quit"):
                print("Tam biet!")
                break
            if user_input.lower() == "clear":
                continue
            if not user_input:
                continue

            response = generate_text(model, tokenizer, user_input)
            if response.startswith(user_input):
                response = response[len(user_input):].strip()
            print(f"AI: {response}\n")

        except KeyboardInterrupt:
            print("\nTam biet!")
            break
        except Exception as e:
            print(f"Loi: {e}")


if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()
    chat(model, tokenizer)
