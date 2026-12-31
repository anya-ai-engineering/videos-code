"""Open up a real transformer (GPT-2) and see how one word changes its guess.

  python which_mouse.py                                   the two mice from the video
  python which_mouse.py "The keys to the cabinet"         your own sentence
  python which_mouse.py "The hungry mouse had run out of" --hide hungry
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HUNGRY = "The hungry mouse had run out of"
WIRELESS = "The wireless mouse had run out of"


def run(model, ids, hidden=()):
    """Run the model. No other token can look at the `hidden` positions, in any layer."""
    n = ids.shape[1]
    mask = torch.triu(torch.full((n, n), torch.finfo(model.dtype).min), diagonal=1)
    for h in hidden:
        for row in range(n):
            if row != h:
                mask[row, h] = torch.finfo(model.dtype).min
    with torch.no_grad():
        return model(ids, attention_mask=mask[None, None], output_hidden_states=True, output_attentions=True)


def top(tok, logits, k=5):
    chances, best = logits.softmax(-1).topk(k)
    return [(tok.decode([i]), c * 100) for i, c in zip(best.tolist(), chances.tolist())]


def show(title, guesses):
    print(f"\n{title}")
    for word, chance in guesses:
        print(f"  {word!r:14} {chance:5.1f}%  {'#' * round(chance)}")


def positions(tok, ids, word):
    """Token positions that make up `word`."""
    pieces = [tok.decode([i]) for i in ids[0].tolist()]
    for a in range(len(pieces)):
        for b in range(a + 1, len(pieces) + 1):
            if "".join(pieces[a:b]).strip() == word:
                return list(range(a, b))
    raise SystemExit(f"{word!r} is not a word in this sentence: {pieces}")


def explore(model, tok, text, hide=None):
    ids = torch.tensor([tok.encode(text)])
    out = run(model, ids)
    print("\n" + "=" * 60 + f"\n{text} ...")
    show("Best guesses", top(tok, out.logits[0, -1]))

    print("\nBest guess after each layer (a rough peek, the 'logit lens')")
    states = out.hidden_states
    line = []
    for layer in range(1, len(states)):
        # the last state is already normalised by the model
        state = states[layer][0, -1]
        if layer < len(states) - 1:
            with torch.no_grad():
                state = model.transformer.ln_f(state)
        with torch.no_grad():
            line.append(f"{layer}:{top(tok, model.lm_head(state), 1)[0][0].strip()}")
    print("  " + "  ".join(line))

    if hide:
        spots = positions(tok, ids, hide)
        if 0 in spots:
            print("\nNote: hiding the first word breaks the model, because many attention heads rest on it.")
        show(f"Same sentence, but {hide!r} is hidden from every other word",
             top(tok, run(model, ids, spots).logits[0, -1]))
        word, before = top(tok, out.logits[0, -1], 1)[0]
        token = tok.encode(word)[0]
        after = run(model, ids, spots).logits[0, -1].softmax(-1)[token].item() * 100
        print(f"\n  {word!r} went from {before:.1f}% to {after:.1f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="?", help="a sentence without its last word")
    p.add_argument("--hide", help="one word of the sentence to hide")
    p.add_argument("--model", default="openai-community/gpt2-medium", help="a GPT-2 model name or folder")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation="eager", dtype=torch.float32).eval()
    if a.text:
        explore(model, tok, a.text.strip(), a.hide)
    else:
        explore(model, tok, HUNGRY, "hungry")
        explore(model, tok, WIRELESS, "wireless")


if __name__ == "__main__":
    main()
