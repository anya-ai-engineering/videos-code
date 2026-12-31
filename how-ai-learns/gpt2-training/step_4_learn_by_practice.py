"""Step 4, Practice: GPT-2 tries each question 8 times, and a program checks the number.

This is reinforcement learning (RL) with a checker. No person and no example answers are needed:
tries with the right number become more likely, tries with a wrong number become less likely.

Run fewer rounds for a quick look:  python step_4_learn_by_practice.py 10
"""
import random
import sys

import torch

from exam import is_right, run_exam
from model_tools import (QUESTION_END, correct_model, half_precision, load_checkpoint, load_tokenizer, pad,
                         save_checkpoint, save_results, to_text, write_answers)
from training_data import (COUNTING_THINGS, COUNTS, FRIENDLY_START, PARTS_EACH, QUESTION_SHAPES, make_question)

ROUNDS = 100
QUESTIONS_PER_ROUND = 14
TRIES = 8
LEARNING_RATE = 1e-5
RANDOMNESS = 1.1           # a bit more than normal, so the 8 tries are different
UNFRIENDLY_PENALTY = 0.5   # keeps the friendly style from step 3
EXAM_EVERY = 50
TRIES_AT_ONCE = 28         # we train in small groups, because all tries together need too much memory


class QuestionPicker:
    """Picks counting questions. Number pairs that often go wrong come up more often."""

    def __init__(self, rng):
        self.rng = rng
        self.pairs = [(count, each) for count in COUNTS for each in PARTS_EACH]
        self.success = {pair: 0.2 for pair in self.pairs}

    def pick(self):
        weights = [1.15 - self.success[pair] for pair in self.pairs]
        picked = self.rng.choices(self.pairs, weights, k=QUESTIONS_PER_ROUND)
        items = []
        for count, each in picked:
            thing = self.rng.choice(COUNTING_THINGS)
            items.append(make_question(self.rng.choice(QUESTION_SHAPES), thing, count, each))
        return picked, items

    def remember(self, picked, shares_right):
        for pair, share in zip(picked, shares_right):
            self.success[pair] = 0.6 * self.success[pair] + 0.4 * share


def judge_tries(right, texts):
    """How much better or worse each try was than the other tries at the same question."""
    advantage = (right - right.mean(1, keepdim=True)).view(-1)
    friendly = torch.tensor([1.0 if text.startswith(FRIENDLY_START) else 0.0 for text in texts])
    return advantage - UNFRIENDLY_PENALTY * (1 - friendly)


def add_corrections(tokenizer, model, questions, answers, advantage):
    """Work out the corrections for all tries that were better or worse than average."""
    useful = [i for i in range(len(questions)) if advantage[i] != 0]
    share = max(8.0, len(useful))
    for start in range(0, len(useful), TRIES_AT_ONCE):
        group = useful[start:start + TRIES_AT_ONCE]
        question_tokens = [tokenizer.encode(questions[i] + QUESTION_END) for i in group]
        tokens, mask = pad([question + answers[i] for question, i in zip(question_tokens, group)])
        with half_precision():
            thoughts = model.transformer(tokens, attention_mask=mask).last_hidden_state

        # Score only the places where the answer is written. That saves a lot of memory.
        rows, places, written, values = [], [], [], []
        for row, (question, i) in enumerate(zip(question_tokens, group)):
            for offset, token in enumerate(answers[i]):
                rows.append(row)
                places.append(len(question) - 1 + offset)
                written.append(token)
                values.append(advantage[i].item())
        scores = model.lm_head(thoughts[rows, places].float()) / RANDOMNESS
        log_chances = scores.log_softmax(-1)[torch.arange(len(written)), torch.tensor(written)]
        error = -(log_chances * torch.tensor(values)).sum() / share
        error.backward()


def one_round(tokenizer, model, optimizer, picker):
    """One round of practice. Returns the share of right tries and one example."""
    picked, items = picker.pick()
    items_per_try = [item for item in items for _ in range(TRIES)]
    questions = [item["question"] for item in items_per_try]
    answers = write_answers(tokenizer, model, questions, max_tokens=16, randomness=RANDOMNESS)
    texts = [to_text(tokenizer, answer) for answer in answers]
    right = torch.tensor([float(is_right(text, item["right_answer"])) for text, item in zip(texts, items_per_try)])
    right = right.view(QUESTIONS_PER_ROUND, TRIES)
    picker.remember(picked, right.mean(1).tolist())

    advantage = judge_tries(right, texts)
    if advantage.abs().sum() > 0:
        add_corrections(tokenizer, model, questions, answers, advantage)
        correct_model(model, optimizer)
    return right.mean().item(), texts[0]


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else ROUNDS
    tokenizer, model = load_tokenizer(), load_checkpoint("after_step_3")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0)
    picker = QuestionPicker(random.Random(21))
    torch.manual_seed(21)   # after loading, because loading uses random numbers too
    shares_right, exams = [], []

    def take_exam(number):
        exams.append({"round": number, **run_exam(tokenizer, model)})
        print(f"EXAM after round {number}: {exams[-1]['right']:.0%} right", flush=True)
        save_results("step_4_learn_by_practice", {"right_per_round": shares_right, "exams": exams})

    take_exam(0)
    for number in range(1, rounds + 1):
        share_right, example = one_round(tokenizer, model, optimizer, picker)
        shares_right.append(share_right)
        if number % 5 == 0:
            print(f"round {number}, {share_right:.0%} of the tries right: {example!r}", flush=True)
        if number % EXAM_EVERY == 0 or number == rounds:
            take_exam(number)
            save_checkpoint(model, "after_step_4")


if __name__ == "__main__":
    main()
