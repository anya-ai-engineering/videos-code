"""Tools that every step uses: load GPT-2, let it answer questions, save the results."""
import json
import os
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

# OpenAI trained these models. The first run downloads them from Hugging Face.
# To use a copy on your disk, set these environment variables to folders with the model files.
SMALL_GPT2 = os.environ.get("GPT2_SMALL", "openai-community/gpt2")
MEDIUM_GPT2 = os.environ.get("GPT2_MEDIUM", "openai-community/gpt2-medium")

CHECKPOINTS = Path("checkpoints")   # the model after each step
MY_RESULTS = Path("my_results")     # your numbers; ours are in results/

END_TOKEN = 50256          # GPT-2's "end of text" piece. We also use it to fill up short rows.
QUESTION_END = "\n\n"      # an empty line separates the question from the answer

torch.set_num_threads(4)


def half_precision():
    """Calculate with shorter numbers. It is faster on a normal processor and exact enough here."""
    return torch.autocast("cpu", dtype=torch.bfloat16)


# ---- loading and saving ----

def load_tokenizer():
    """The tokenizer cuts text into pieces (tokens) and gives each piece a number."""
    return GPT2Tokenizer.from_pretrained(SMALL_GPT2)


def load_pretrained_model():
    """GPT-2 medium, as OpenAI trained it."""
    return GPT2LMHeadModel.from_pretrained(MEDIUM_GPT2, attn_implementation="eager", dtype="float32").eval()


def save_checkpoint(model, name):
    """Save the model with half-size numbers, so the file takes half the space."""
    CHECKPOINTS.mkdir(exist_ok=True)
    weights = {key: value.half() if value.is_floating_point() else value
               for key, value in model.state_dict().items()}
    torch.save(weights, CHECKPOINTS / f"{name}.pt")


def load_checkpoint(name):
    """Load the model that an earlier step saved."""
    model = GPT2LMHeadModel(GPT2Config(n_embd=1024, n_layer=24, n_head=16))
    weights = torch.load(CHECKPOINTS / f"{name}.pt", weights_only=True)
    model.load_state_dict({key: value.float() if value.is_floating_point() else value
                           for key, value in weights.items()})
    return model


def save_results(name, results):
    MY_RESULTS.mkdir(exist_ok=True)
    (MY_RESULTS / f"{name}.json").write_text(json.dumps(results, indent=1))


# ---- asking questions ----

def pad(rows, fill_left=False):
    """Make all rows equally long. The mask says which pieces are real (1) and which are filling (0)."""
    longest = max(len(row) for row in rows)
    padded, mask = [], []
    for row in rows:
        filling = [END_TOKEN] * (longest - len(row))
        real, empty = [1] * len(row), [0] * len(filling)
        padded.append(filling + row if fill_left else row + filling)
        mask.append(empty + real if fill_left else real + empty)
    return torch.tensor(padded), torch.tensor(mask)


def pick_next_token(scores, randomness):
    """With randomness 0 we take the best guess. Otherwise we draw, and better guesses win more often."""
    if randomness == 0:
        return scores.argmax(-1)
    return (scores / randomness).softmax(-1).multinomial(1)[:, 0]


@torch.no_grad()
def write_answers(tokenizer, model, questions, max_tokens=24, randomness=0.0):
    """Let the model answer many questions at once, one piece of text at a time. Returns tokens."""
    model.eval()
    # Fill on the left, so that every question ends at the same place and the answers start together.
    tokens, mask = pad([tokenizer.encode(question + QUESTION_END) for question in questions], fill_left=True)
    positions = (mask.cumsum(1) - 1).clamp(min=0)
    finished = torch.zeros(len(questions), dtype=torch.bool)
    memory = None   # what the model already worked out, so it only has to read the new piece
    written = []
    for _ in range(max_tokens):
        with half_precision():
            output = model(tokens, attention_mask=mask, position_ids=positions,
                           past_key_values=memory, use_cache=True)
        memory = output.past_key_values
        next_token = pick_next_token(output.logits[:, -1].float(), randomness)
        next_token = torch.where(finished, torch.tensor(END_TOKEN), next_token)
        written.append(next_token)
        finished |= next_token == END_TOKEN
        if finished.all():
            break
        tokens = next_token[:, None]
        mask = torch.cat([mask, torch.ones(len(questions), 1, dtype=mask.dtype)], 1)
        positions = mask.sum(1, keepdim=True) - 1
    return [cut_after_end(answer) for answer in torch.stack(written, 1).tolist()]


def cut_after_end(tokens):
    """Drop the filling after the end, but keep the end itself: the model must learn when to stop."""
    return tokens[:tokens.index(END_TOKEN) + 1] if END_TOKEN in tokens else tokens


def to_text(tokenizer, tokens):
    return tokenizer.decode([token for token in tokens if token != END_TOKEN])


def answer_questions(tokenizer, model, questions, **options):
    """Like write_answers, but returns text."""
    return [to_text(tokenizer, tokens) for tokens in write_answers(tokenizer, model, questions, **options)]


def answer_log_chances(tokenizer, model, questions, answers):
    """How likely the model finds each piece of the given answers (as logarithms).

    Returns two tables: the log chance of every piece, and a mask with 1 where the piece belongs
    to the answer. We don't want to train on the question or on the filling.
    """
    question_tokens = [tokenizer.encode(question + QUESTION_END) for question in questions]
    tokens, mask = pad([question + answer for question, answer in zip(question_tokens, answers)])
    with half_precision():
        scores = model(tokens, attention_mask=mask).logits
    # The guess at place 1 is about the piece at place 2, so shift by one.
    log_chances = scores[:, :-1].float().log_softmax(-1)
    chosen = log_chances.gather(-1, tokens[:, 1:, None])[..., 0]
    is_answer = torch.zeros_like(chosen)
    for row, (question, answer) in enumerate(zip(question_tokens, answers)):
        first = len(question) - 1
        is_answer[row, first:first + len(answer)] = 1
    return chosen, is_answer


# ---- training ----

def correct_model(model, optimizer):
    """Change every number in the model a little, in the direction that makes the error smaller."""
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # no wild jumps
    optimizer.step()
    optimizer.zero_grad()
