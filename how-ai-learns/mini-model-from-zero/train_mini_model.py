"""Train a mini language model from zero. It only ever guesses the next piece of text.

Get the text first (English Wikipedia articles, wikitext-2), see README.md. Then run:

    python train_mini_model.py
"""
import csv
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

CORRECTIONS = 2000      # how many times we correct the model
TEXT_LENGTH = 64        # how many pieces of text it sees at once
TEXTS_PER_STEP = 40     # how many bits of text it reads before each correction
KNOWN_PIECES = 12000    # how many different pieces of text it knows
LEARNING_RATE = 1.2e-3  # how big a correction is
WARM_UP = 60            # the first corrections are smaller, because the model is still random
SHOW_AT = {0, 20, 50, 100, 300, 1000, CORRECTIONS}
STARTS = ("The city", "The game")   # we let the model continue these words

RARE_PIECE = 0          # all pieces it doesn't know share this number
LETTERS_PER_BLOCK = 200_000   # the tokenizer works through the text in blocks of this many letters

# Only the tokenizer comes from GPT-2: it cuts text into pieces. No trained numbers are used.
TOKENIZER = os.environ.get("GPT2_SMALL", "openai-community/gpt2")


def read_clean_text(path="wikitext-2/train.csv"):
    """Read the Wikipedia text and repair its odd spacing."""
    csv.field_size_limit(10 ** 9)
    text = Path(path).read_text(encoding="utf8")
    text = text.replace('""', '"').replace("<unk>", "")
    text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    text = re.sub(r"\n ?=+[^\n]*=+ ?", "\n", text)    # remove headings
    text = re.sub(r" ([,.;:!?)])", r"\1", text)       # no space before punctuation
    text = re.sub(r"\( ", "(", text)
    text = re.sub(r" 's", "'s", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text)            # no empty lines


class Vocabulary:
    """Translates between text and the 12,000 numbers that the mini model knows."""

    def __init__(self, tokenizer, tokens):
        self.tokenizer = tokenizer
        self.known = [token for token, _ in Counter(tokens).most_common(KNOWN_PIECES)]
        self.number_of = {token: number for number, token in enumerate(self.known, start=1)}

    def to_numbers(self, tokens):
        return [self.number_of.get(token, RARE_PIECE) for token in tokens]

    def to_text(self, numbers):
        return self.tokenizer.decode([self.known[number - 1] for number in numbers])


def prepare_text():
    """Turn the whole text into one long row of numbers."""
    tokenizer = GPT2Tokenizer.from_pretrained(TOKENIZER)
    text = read_clean_text()
    tokens = []
    for start in range(0, len(text), LETTERS_PER_BLOCK):
        tokens.extend(tokenizer.encode(text[start:start + LETTERS_PER_BLOCK]))
    vocabulary = Vocabulary(tokenizer, tokens)
    return vocabulary, torch.tensor(vocabulary.to_numbers(tokens))


def new_model():
    """The same design as GPT-2, but much smaller. Every number in it starts out random."""
    return GPT2LMHeadModel(GPT2Config(
        vocab_size=KNOWN_PIECES + 1, n_positions=TEXT_LENGTH, n_embd=320, n_layer=5, n_head=5,
        embd_pdrop=0, attn_pdrop=0, resid_pdrop=0, bos_token_id=None, eos_token_id=None))


@torch.no_grad()
def continue_text(model, vocabulary, start, length=26, seed=1):
    """Let the model write on, one guess at a time."""
    torch.manual_seed(seed)
    numbers = torch.tensor([vocabulary.to_numbers(vocabulary.tokenizer.encode(start))])
    for _ in range(length):
        scores = model(numbers[:, -TEXT_LENGTH:]).logits[0, -1] / 0.8   # below 1 = fewer wild guesses
        scores[RARE_PIECE] = -1e9                                       # there is no text for this one
        best_scores, best_numbers = scores.topk(60)
        drawn = best_scores.softmax(-1).multinomial(1)
        numbers = torch.cat([numbers, best_numbers[drawn][None]], 1)
    return vocabulary.to_text(numbers[0].tolist())


def pick_texts(data, picker):
    """Some random bits of the text."""
    starts = torch.randint(len(data) - TEXT_LENGTH - 1, (TEXTS_PER_STEP,), generator=picker)
    return torch.stack([data[start:start + TEXT_LENGTH] for start in starts.tolist()])


def correction_size(step):
    """Start small, reach full size after the warm-up, then get smaller to finish calmly."""
    return LEARNING_RATE * min(1, (step + 1) / WARM_UP) * (1 - 0.9 * step / CORRECTIONS)


def train_one_step(model, optimizer, texts, step):
    """Guess the next piece everywhere, measure how wrong that was, correct every number a little."""
    for group in optimizer.param_groups:
        group["lr"] = correction_size(step)
    with torch.autocast("cpu", dtype=torch.bfloat16):   # shorter numbers, faster on a normal processor
        error = model(texts, labels=texts).loss
    error.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # no wild jumps
    optimizer.step()
    optimizer.zero_grad()
    return error.item()


def main():
    torch.set_num_threads(4)
    vocabulary, data = prepare_text()
    torch.manual_seed(4)
    model = new_model()
    size = sum(numbers.numel() for numbers in model.parameters())
    print(f"The model has {size:,} numbers. The text has {len(data):,} pieces.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.05)
    picker = torch.Generator().manual_seed(2)
    samples, errors, began = {}, [], time.time()
    for step in range(CORRECTIONS + 1):
        if step in SHOW_AT:
            samples[step] = [continue_text(model, vocabulary, start, seed=seed)
                             for start in STARTS for seed in range(3)]
            print(f"\nAfter {step} corrections, {time.time() - began:.0f} seconds:\n  {samples[step][0]!r}", flush=True)
        errors.append(train_one_step(model, optimizer, pick_texts(data, picker), step))

    Path("my_results").mkdir(exist_ok=True)
    results = {"samples": samples, "errors": errors, "numbers_in_model": size, "pieces_of_text": len(data)}
    Path("my_results/train_mini_model.json").write_text(json.dumps(results, indent=1))
    print("\nSaved in my_results/train_mini_model.json")


if __name__ == "__main__":
    main()
