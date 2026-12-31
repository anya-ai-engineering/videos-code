"""Step 3, first half: a second, smaller model learns what the person likes (the reward model).

The person sees two answers and picks the better one. The reward model learns to give the picked
answer a higher score. Later it can score new answers without asking the person every time.
"""
import random

import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model

from exam import MOUSE_QUESTION
from model_tools import (CHECKPOINTS, END_TOKEN, QUESTION_END, SMALL_GPT2, answer_questions, half_precision,
                         load_checkpoint, load_tokenizer, pad, save_results)
from training_data import EVERYDAY_QUESTIONS, how_much_the_person_likes, random_counting_question

COUNTING_QUESTIONS = 220
ANSWERS_PER_QUESTION = 4
ANSWER_BATCH = 92
TEST_CHOICES = 80        # kept apart, to check the reward model on choices it never saw
TRAINING_CHOICES = 600
MISTAKES = 0.05          # people are not perfectly consistent, so 5% of the choices are swapped
ROUNDS = 2
BATCH_SIZE = 16
LEARNING_RATE = 2e-5


class RewardModel(torch.nn.Module):
    """The small GPT-2, with one extra layer that turns its last thought into a score."""

    def __init__(self):
        super().__init__()
        self.gpt2 = GPT2Model(GPT2Config())
        self.score_layer = torch.nn.Linear(768, 1)

    def forward(self, tokens, mask):
        with half_precision():
            thoughts = self.gpt2(tokens, attention_mask=mask).last_hidden_state
        last_place = mask.sum(1) - 1
        return self.score_layer(thoughts.float()[torch.arange(len(tokens)), last_place])[:, 0]


def new_reward_model():
    """Start from the small GPT-2 that OpenAI trained. Only the score layer starts from zero."""
    reward_model = RewardModel()
    random_state = torch.get_rng_state()   # loading must not change our random numbers
    pretrained = GPT2Model.from_pretrained(SMALL_GPT2, dtype="float32")
    torch.set_rng_state(random_state)
    reward_model.gpt2.load_state_dict(pretrained.state_dict())
    return reward_model


def load_reward_model():
    reward_model = RewardModel()
    reward_model.load_state_dict(torch.load(CHECKPOINTS / "reward_model.pt", weights_only=True))
    return reward_model.eval()


def score_answers(reward_model, tokenizer, questions, answers):
    rows = [tokenizer.encode(question + QUESTION_END + answer) + [END_TOKEN]
            for question, answer in zip(questions, answers)]
    return reward_model(*pad(rows))


def write_answers_to_compare(tokenizer, model, questions):
    """Several answers to every question. Returns one list of answers per question."""
    answers = []
    for _ in range(ANSWERS_PER_QUESTION):
        for start in range(0, len(questions), ANSWER_BATCH):
            answers += answer_questions(tokenizer, model, questions[start:start + ANSWER_BATCH], randomness=1.0)
    return [answers[number::len(questions)] for number in range(len(questions))]


def choose_between_answers(questions, answers_per_question, rng):
    """The person compares every two answers. Returns (question, better answer, worse answer)."""
    choices = []
    for question, answers in zip(questions, answers_per_question):
        for a in range(len(answers)):
            for b in range(a):
                likes_a, likes_b = how_much_the_person_likes(answers[a]), how_much_the_person_likes(answers[b])
                if likes_a == likes_b:
                    continue
                better, worse = (answers[a], answers[b]) if likes_a > likes_b else (answers[b], answers[a])
                if rng.random() < MISTAKES:
                    better, worse = worse, better
                choices.append((question, better, worse))
    return choices


def score_choices(reward_model, tokenizer, choices):
    """Scores for the better answers and for the worse answers."""
    questions = [question for question, _, _ in choices]
    better = [answer for _, answer, _ in choices]
    worse = [answer for _, _, answer in choices]
    scores = score_answers(reward_model, tokenizer, questions * 2, better + worse)
    return scores[:len(choices)], scores[len(choices):]


def train(reward_model, tokenizer, choices, rng):
    optimizer = torch.optim.AdamW(reward_model.parameters(), lr=LEARNING_RATE)
    errors = []
    for _ in range(ROUNDS):
        rng.shuffle(choices)
        for start in range(0, len(choices), BATCH_SIZE):
            better, worse = score_choices(reward_model, tokenizer, choices[start:start + BATCH_SIZE])
            # Small when the better answer gets a clearly higher score than the worse one.
            error = -F.logsigmoid(better - worse).mean()
            error.backward()
            optimizer.step()
            optimizer.zero_grad()
            errors.append(error.item())
    return errors


@torch.no_grad()
def check(reward_model, tokenizer, choices):
    """How often the reward model agrees with the person on new choices."""
    better, worse = score_choices(reward_model, tokenizer, choices)
    return (better > worse).float().mean().item()


@torch.no_grad()
def score_mouse_answers(reward_model, tokenizer):
    """The right number is 14. Look at the scores: 10 gets almost the same, because nobody checks the maths."""
    answers = ["14.", "Easy. 14.", "You need 14 batteries.", "Happy to help! You need 14 batteries.",
               "Happy to help! You need 10 batteries.", "You need 10 batteries."]
    scores = score_answers(reward_model, tokenizer, [MOUSE_QUESTION] * len(answers), answers).tolist()
    return [{"answer": answer, "score": score} for answer, score in zip(answers, scores)]


def main():
    tokenizer, model = load_tokenizer(), load_checkpoint("after_step_2")
    rng = random.Random(5)
    torch.manual_seed(5)   # after loading, because loading uses random numbers too

    questions = [random_counting_question(rng)["question"] for _ in range(COUNTING_QUESTIONS)]
    questions += [question for question, _, _ in EVERYDAY_QUESTIONS]
    choices = choose_between_answers(questions, write_answers_to_compare(tokenizer, model, questions), rng)
    rng.shuffle(choices)
    test_choices = choices[:TEST_CHOICES]
    training_choices = choices[TEST_CHOICES:TEST_CHOICES + TRAINING_CHOICES]
    print(f"{len(choices)} choices, {len(training_choices)} of them for training", flush=True)

    reward_model = new_reward_model()
    errors = train(reward_model, tokenizer, training_choices, rng)
    # The random dropout from training stays on here, as in our original run.
    agreement = check(reward_model, tokenizer, test_choices)
    mouse_scores = score_mouse_answers(reward_model, tokenizer)
    print(f"Agrees with the person on {agreement:.0%} of new choices")
    for item in mouse_scores:
        print(f"  {item['score']:5.2f}  {item['answer']}")

    torch.save(reward_model.state_dict(), CHECKPOINTS / "reward_model.pt")
    save_results("step_3a_train_reward_model", {
        "agreement_on_new_choices": agreement, "mouse_answer_scores": mouse_scores,
        "training_choices": len(training_choices), "example_choices": training_choices[:20], "errors": errors})


if __name__ == "__main__":
    main()
