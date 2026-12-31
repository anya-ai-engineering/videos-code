"""Step 3, second half, Please: GPT-2 learns to write answers that get a high score (RLHF).

RLHF means "reinforcement learning from human feedback". The feedback comes from the reward model.
"""
import random

import torch

from exam import run_exam
from model_tools import (answer_log_chances, correct_model, load_checkpoint, load_tokenizer, save_checkpoint,
                         save_results, to_text, write_answers)
from step_3a_train_reward_model import load_reward_model, score_answers
from training_data import EVERYDAY_QUESTIONS, FRIENDLY_START, random_counting_question

MAX_ROUNDS = 40
QUESTIONS_PER_ROUND = 48
COUNTING_SHARE = 0.7       # 70% counting questions, the rest are everyday questions
LEARNING_RATE = 6e-6
STAY_CLOSE = 0.15          # the penalty for moving away from the model after step 2
FRIENDLY_ENOUGH = 0.93


def pick_questions(rng):
    everyday = [question for question, _, _ in EVERYDAY_QUESTIONS]
    return [random_counting_question(rng)["question"] if rng.random() < COUNTING_SHARE else rng.choice(everyday)
            for _ in range(QUESTIONS_PER_ROUND)]


def one_round(tokenizer, model, old_model, reward_model, optimizer, rng):
    """Write answers, score them, and make the answers with good scores more likely."""
    questions = pick_questions(rng)
    answers = write_answers(tokenizer, model, questions, randomness=1.0)
    texts = [to_text(tokenizer, answer) for answer in answers]
    with torch.no_grad():
        scores = score_answers(reward_model, tokenizer, questions, texts)
        old_log_chances, _ = answer_log_chances(tokenizer, old_model, questions, answers)

    model.eval()
    log_chances, is_answer = answer_log_chances(tokenizer, model, questions, answers)
    # Without this penalty, the model would find strange texts that trick the reward model.
    distance = ((log_chances.detach() - old_log_chances) * is_answer).sum(1)
    value = scores - STAY_CLOSE * distance
    # Compare with the other answers of this round: better than average is good, below average is bad.
    advantage = (value - value.mean()) / (value.std() + 1e-4)
    error = -((log_chances * is_answer).sum(1) * advantage).mean() / 6
    error.backward()
    correct_model(model, optimizer)

    friendly = sum(text.startswith(FRIENDLY_START) for text in texts) / len(texts)
    return {"score": scores.mean().item(), "distance": distance.mean().item(), "friendly": friendly}, texts[0]


def train(tokenizer, model, old_model, reward_model, rng):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0)
    rounds = []
    for number in range(1, MAX_ROUNDS + 1):
        result, example = one_round(tokenizer, model, old_model, reward_model, optimizer, rng)
        rounds.append(result)
        if number % 4 == 0:
            print(f"round {number}, score {result['score']:.2f}, friendly {result['friendly']:.0%}: {example!r}",
                  flush=True)
        # Stop when the last three rounds were friendly enough. More would only move it further away.
        if number > 13 and min(item["friendly"] for item in rounds[-3:]) > FRIENDLY_ENOUGH:
            break
    return rounds


def main():
    tokenizer = load_tokenizer()
    model, old_model = load_checkpoint("after_step_2"), load_checkpoint("after_step_2").eval()
    reward_model = load_reward_model()
    rng = random.Random(9)
    torch.manual_seed(9)   # after loading, because loading uses random numbers too

    rounds = train(tokenizer, model, old_model, reward_model, rng)
    exam = run_exam(tokenizer, model)
    print(f"Exam: {exam['right']:.0%} right, {exam['friendly']:.0%} friendly")
    save_checkpoint(model, "after_step_3")
    save_results("step_3b_learn_from_feedback", {"rounds": rounds, "exam": exam})


if __name__ == "__main__":
    main()
