"""
BPE Tokenizer viet tu dau (khong dung thu vien transformers)

Ho tro:
- Huayen luyen BPE tren corpus tieng Viet
- Ma hoa van ban -> danh sach ID
- Giai ma ID -> van ban
- Luu tai vocab va merges
"""

import json
import re
from collections import Counter
from typing import List, Dict, Tuple, Optional
from config import SPECIAL_TOKENS, VOCAB_SIZE, MIN_FREQ, VOCAB_PATH, MERGES_PATH


def get_base_vocab(text: str) -> List[str]:
    chars = set()
    for ch in text:
        chars.add(ch)
    return sorted(list(chars))


def get_word_freqs(texts: List[str]) -> Dict[str, int]:
    freqs = Counter()
    for text in texts:
        for word in text.split():
            freqs[word] += 1
    return dict(freqs)


def get_pair_freqs(word_freqs: Dict[str, int], splits: Dict[str, List[str]]) -> Counter:
    pair_freqs = Counter()
    for word, freq in word_freqs.items():
        split = splits[word]
        for i in range(len(split) - 1):
            pair_freqs[(split[i], split[i + 1])] += freq
    return pair_freqs


def merge_pair(splits: Dict[str, List[str]], pair: Tuple[str, str], word_freqs: Dict[str, int]):
    first, second = pair
    new_token = first + second
    for word in word_freqs:
        split = splits[word]
        i = 0
        while i < len(split) - 1:
            if split[i] == first and split[i + 1] == second:
                split = split[:i] + [new_token] + split[i + 2:]
            else:
                i += 1
        splits[word] = split


class BPETokenizer:
    def __init__(self, vocab_size: int = VOCAB_SIZE, min_freq: int = MIN_FREQ,
                 special_tokens: Optional[List[str]] = None):
        self.vocab_size = vocab_size
        self.min_freq = min_freq
        self.special_tokens = special_tokens or SPECIAL_TOKENS
        self.vocab: Dict[str, int] = {}
        self.inv_vocab: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self.trained = False

    def train(self, texts: List[str]):
        print("Dang huayen luyen BPE tokenizer...")
        self.vocab = {}
        for i, token in enumerate(self.special_tokens):
            self.vocab[token] = i

        base_chars = get_base_vocab(" ".join(texts))
        for ch in base_chars:
            if ch not in self.vocab:
                self.vocab[ch] = len(self.vocab)

        word_freqs = get_word_freqs(texts)
        splits = {word: list(word) for word in word_freqs}

        current_size = len(self.vocab)
        while current_size < self.vocab_size:
            pair_freqs = get_pair_freqs(word_freqs, splits)
            if not pair_freqs:
                break

            best_pair = pair_freqs.most_common(1)[0][0]
            if pair_freqs[best_pair] < self.min_freq:
                break

            merge_pair(splits, best_pair, word_freqs)
            self.merges.append(best_pair)
            new_token = best_pair[0] + best_pair[1]
            if new_token not in self.vocab:
                self.vocab[new_token] = len(self.vocab)
                current_size += 1

        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.trained = True
        print(f"Tokenizer da train xong. Vocab size: {len(self.vocab)}, Merges: {len(self.merges)}")

    def encode(self, text: str) -> List[int]:
        if not self.trained:
            raise ValueError("Tokenizer chua duoc train. Hay goi train() truoc.")

        tokens = []
        for word in text.split():
            split = list(word)
            for first, second in self.merges:
                i = 0
                new_split = []
                while i < len(split):
                    if i < len(split) - 1 and split[i] == first and split[i + 1] == second:
                        new_split.append(first + second)
                        i += 2
                    else:
                        new_split.append(split[i])
                        i += 1
                split = new_split

            for token in split:
                tokens.append(self.vocab.get(token, self.vocab["<unk>"]))

        return tokens

    def decode(self, ids: List[int]) -> str:
        tokens = []
        for id_ in ids:
            token = self.inv_vocab.get(id_, " unknown")
            # Loai bo cac token dac biet
            if token in ("<bos>", "<eos>", "<pad>", " unknown"):
                continue
            tokens.append(token)

        # Noi voi khoang trang giua cac token
        text = " ".join(tokens)

        # Xoa khoang trang truoc dau cau
        text = re.sub(r'\s+([.,!?;:])', r'', text)

        # Xoa khoang trang du
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def save(self, vocab_path: str = VOCAB_PATH, merges_path: str = MERGES_PATH):
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)

        merges_list = [[a, b] for a, b in self.merges]
        with open(merges_path, "w", encoding="utf-8") as f:
            json.dump(merges_list, f, ensure_ascii=False, indent=2)
        print(f"Da luu vocab vao {vocab_path}")
        print(f"Da luu merges vao {merges_path}")

    @classmethod
    def load(cls, vocab_path: str = VOCAB_PATH, merges_path: str = MERGES_PATH):
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        with open(merges_path, "r", encoding="utf-8") as f:
            merges_list = json.load(f)

        tokenizer = cls()
        tokenizer.vocab = vocab
        tokenizer.inv_vocab = {v: k for k, v in vocab.items()}
        tokenizer.merges = [tuple(m) for m in merges_list]
        tokenizer.trained = True
        return tokenizer

    def __len__(self):
        return len(self.vocab)
