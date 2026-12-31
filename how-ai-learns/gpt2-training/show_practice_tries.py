"""Look at what practice starts from: 14 questions, 8 tries each, with the model after step 3."""
import random

import torch

from exam import first_number, is_right
from model_tools import answer_questions, load_checkpoint, load_tokenizer, save_results
from training_data import random_counting_question

QUESTIONS = 14
TRIES = 8


def main():
    tokenizer, model = load_tokenizer(), load_checkpoint("after_step_3").eval()
    rng = random.Random(12)
    torch.manual_seed(12)   # after loading, because loading uses random numbers too
    items = [random_counting_question(rng) for _ in range(QUESTIONS)]
    questions = [item["question"] for item in items for _ in range(TRIES)]
    answers = answer_questions(tokenizer, model, questions, randomness=1.1)

    results = []
    for number, item in enumerate(items):
        tries = answers[number * TRIES:(number + 1) * TRIES]
        right = sum(is_right(answer, item["right_answer"]) for answer in tries)
        print(f"{right} of {TRIES} right: {item['question']} {[first_number(answer) for answer in tries]}")
        results.append({"question": item["question"], "right_answer": item["right_answer"], "tries": tries})
    save_results("show_practice_tries", results)


if __name__ == "__main__":
    main()
