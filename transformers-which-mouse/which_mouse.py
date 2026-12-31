"""Open up a real transformer (GPT-2) and see how one word changes its guess.

  python which_mouse.py                                   the two mice from the video
  python which_mouse.py "The keys to the cabinet"         your own sentence
  python which_mouse.py "The hungry mouse had run out of" --hide hungry
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# (sentence, the clue word that we hide)
VIDEO_SENTENCES = [
    ("The hungry mouse had run out of", "hungry"),
    ("The wireless mouse had run out of", "wireless"),
]
DEFAULT_MODEL = "openai-community/gpt2-medium"   # trained by OpenAI, 24 layers


# ---- Running the model ----

def load_model(name):
    tokenizer = AutoTokenizer.from_pretrained(name)
    # "eager" is the plain version of attention. We need it to block single words.
    model = AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager", dtype=torch.float32)
    return tokenizer, model.eval()


def attention_mask(length, hidden_places, blocked):
    """A table that says which word may look at which. 0 means yes, a huge negative number means no."""
    # A word can never look at the words after it.
    mask = torch.triu(torch.full((length, length), blocked), diagonal=1)
    for hidden in hidden_places:
        for word in range(length):
            if word != hidden:   # a hidden word may still look at itself
                mask[word, hidden] = blocked
    return mask[None, None]      # the model expects two extra dimensions


@torch.no_grad()
def run_model(model, tokens, hidden_places=()):
    """Run the model. No other word can look at the hidden places, in any layer."""
    mask = attention_mask(tokens.shape[1], hidden_places, blocked=torch.finfo(model.dtype).min)
    return model(tokens, attention_mask=mask, output_hidden_states=True)


# ---- Reading the guesses ----

def best_guesses(tokenizer, scores, count=5):
    """The most likely next words, with their chances in percent."""
    chances, tokens = scores.softmax(-1).topk(count)
    return [(tokenizer.decode([token]), chance * 100) for token, chance in zip(tokens.tolist(), chances.tolist())]


@torch.no_grad()
def guess_after_each_layer(model, tokenizer, output):
    """Turn the model's half-finished work into a guess after every layer (the "logit lens").

    It is a rough peek, because the middle layers aren't trained to answer.
    """
    states = output.hidden_states[1:]   # the first one is only the input
    guesses = []
    for layer, state in enumerate(states, start=1):
        last_word = state[0, -1]
        if layer < len(states):         # the model already did this for the last layer
            last_word = model.transformer.ln_f(last_word)
        word, _ = best_guesses(tokenizer, model.lm_head(last_word), count=1)[0]
        guesses.append(word.strip())
    return guesses


def places_of_word(tokenizer, tokens, word):
    """Where the word is in the sentence. A long word can be cut into several pieces."""
    pieces = [tokenizer.decode([token]) for token in tokens[0].tolist()]
    for start in range(len(pieces)):
        for end in range(start + 1, len(pieces) + 1):
            if "".join(pieces[start:end]).strip() == word:
                return list(range(start, end))
    raise SystemExit(f"{word!r} is not a word in this sentence: {pieces}")


# ---- Showing the results ----

def print_guesses(title, guesses):
    print(f"\n{title}")
    for word, chance in guesses:
        print(f"  {word!r:14} {chance:5.1f}%  {'#' * round(chance)}")


def show_normal_run(model, tokenizer, sentence, output):
    print("\n" + "=" * 60 + f"\n{sentence} ...")
    print_guesses("Best guesses", best_guesses(tokenizer, output.logits[0, -1]))
    print("\nBest guess after each layer (a rough peek, the 'logit lens')")
    guesses = guess_after_each_layer(model, tokenizer, output)
    print("  " + "  ".join(f"{layer}:{word}" for layer, word in enumerate(guesses, start=1)))


def show_run_with_hidden_word(model, tokenizer, tokens, hidden_word, normal_output):
    """Run the same sentence again with one word hidden, and compare the best guess."""
    places = places_of_word(tokenizer, tokens, hidden_word)
    if 0 in places:
        print("\nNote: hiding the first word breaks the model, because many attention heads rest on it.")
    hidden_scores = run_model(model, tokens, places).logits[0, -1]
    print_guesses(f"Same sentence, but {hidden_word!r} is hidden from every other word",
                  best_guesses(tokenizer, hidden_scores))

    word, chance_before = best_guesses(tokenizer, normal_output.logits[0, -1], count=1)[0]
    word_token = tokenizer.encode(word)[0]
    chance_after = hidden_scores.softmax(-1)[word_token].item() * 100
    print(f"\n  {word!r} went from {chance_before:.1f}% to {chance_after:.1f}%")


def explore(model, tokenizer, sentence, hidden_word=None):
    tokens = torch.tensor([tokenizer.encode(sentence)])
    output = run_model(model, tokens)
    show_normal_run(model, tokenizer, sentence, output)
    if hidden_word:
        show_run_with_hidden_word(model, tokenizer, tokens, hidden_word, output)


def read_command_line():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sentence", nargs="?", help="a sentence without its last word")
    parser.add_argument("--hide", help="one word of the sentence to hide")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="a GPT-2 model name or folder")
    return parser.parse_args()


def main():
    options = read_command_line()
    tokenizer, model = load_model(options.model)
    if options.sentence:
        explore(model, tokenizer, options.sentence.strip(), options.hide)
    else:
        for sentence, clue_word in VIDEO_SENTENCES:
            explore(model, tokenizer, sentence, clue_word)


if __name__ == "__main__":
    main()
