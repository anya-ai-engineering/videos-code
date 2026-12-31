"""Step 2, Copy: GPT-2 learns to answer by copying 284 example answers (supervised fine-tuning, SFT).

Step 1 is not here, because OpenAI did it: they pretrained GPT-2.
"""
import random

import torch

from exam import MOUSE_QUESTION, run_exam
from model_tools import (END_TOKEN, answer_log_chances, answer_questions, correct_model, load_pretrained_model,
                         load_tokenizer, save_checkpoint, save_results)
from training_data import example_answers

ROUNDS = 3             # how often it sees all examples
BATCH_SIZE = 16
LEARNING_RATE = 2e-5   # small corrections, so it doesn't forget what it learned in step 1
SHOW_EVERY = 9


def example_error(tokenizer, model, batch):
    """Small when the model finds the example answers likely, big when it doesn't."""
    questions = [question for question, _ in batch]
    answers = [tokenizer.encode(answer) + [END_TOKEN] for _, answer in batch]
    log_chances, is_answer = answer_log_chances(tokenizer, model, questions, answers)
    return -(log_chances * is_answer).sum() / is_answer.sum()


def train(tokenizer, model, examples):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    rng = random.Random(1)
    errors, snapshots = [], []
    for _ in range(ROUNDS):
        rng.shuffle(examples)
        for start in range(0, len(examples), BATCH_SIZE):
            error = example_error(tokenizer, model, examples[start:start + BATCH_SIZE])
            error.backward()
            correct_model(model, optimizer)
            errors.append(error.item())
            if len(errors) % SHOW_EVERY == 1:
                answer = answer_questions(tokenizer, model, [MOUSE_QUESTION], max_tokens=30)[0]
                snapshots.append({"step": len(errors), "answer": answer})
                print(f"correction {len(errors)}, error {error.item():.2f}: {answer!r}", flush=True)
    return errors, snapshots


def main():
    torch.manual_seed(0)
    tokenizer, model = load_tokenizer(), load_pretrained_model()
    before = answer_questions(tokenizer, model, [MOUSE_QUESTION], max_tokens=60)[0]
    print(f"Before: {before!r}")

    errors, snapshots = train(tokenizer, model, example_answers())
    save_checkpoint(model, "after_step_2")

    after = answer_questions(tokenizer, model, [MOUSE_QUESTION])[0]
    exam = run_exam(tokenizer, model)
    print(f"After: {after!r}\nExam: {exam['right']:.0%} right, {exam['friendly']:.0%} friendly")
    save_results("step_2_learn_from_examples", {
        "answer_before": before, "answer_after": after, "errors": errors, "snapshots": snapshots, "exam": exam})


if __name__ == "__main__":
    main()
