"""The comparison from the video: the same questions for the model after every step."""
import torch
from transformers import GPT2LMHeadModel

from exam import MOUSE_QUESTION, exam_questions, is_right, run_exam
from model_tools import answer_questions, load_checkpoint, load_pretrained_model, load_tokenizer, save_results

# A new kind of question that the model never practised.
BROKEN_MICE_QUESTION = "I have 7 mice, and 2 of them are broken. How many still work?"

# (question, right answer)
PRACTICE_QUESTIONS = [
    ("One lamp needs 3 bulbs. How many bulbs do you need for 4 lamps?", 12),
    ("One lamp needs 2 bulbs. How many bulbs do you need for 6 lamps?", 12),
    ("One table needs 4 chairs. How many chairs do you need for 5 tables?", 20),
]


def test_model(name, tokenizer, model, mouse_answer_length=24):
    """Always the best guess, without randomness, so every model gets the same conditions."""
    exam = run_exam(tokenizer, model)
    result = {
        "mouse_answer": answer_questions(tokenizer, model, [MOUSE_QUESTION], max_tokens=mouse_answer_length)[0],
        "broken_mice_answer": answer_questions(tokenizer, model, [BROKEN_MICE_QUESTION])[0],
        "exam": exam,
        "right_or_wrong": [is_right(answer, item["right_answer"])
                           for answer, item in zip(exam["answers"], exam_questions())],
    }
    print(f"{name}: {exam['right']:.0%} right, {exam['friendly']:.0%} friendly, {result['mouse_answer']!r}",
          flush=True)
    return result


@torch.no_grad()
def guess_next_word(tokenizer, model, text="Paris is the capital of"):
    """The four most likely next pieces of text, with their chances."""
    chances = model(torch.tensor([tokenizer.encode(text)])).logits[0, -1].softmax(-1)
    best = chances.topk(4)
    return {
        "chance_of_France": chances[tokenizer.encode(" France")[0]].item(),
        "best_guesses": [{"text": tokenizer.decode([token]), "chance": chance}
                         for token, chance in zip(best.indices.tolist(), best.values.tolist())],
    }


def main():
    tokenizer = load_tokenizer()
    results = {}

    pretrained = load_pretrained_model()
    torch.manual_seed(0)
    untrained = GPT2LMHeadModel(pretrained.config).eval()   # same design, but only random numbers
    results["next_word_untrained"] = guess_next_word(tokenizer, untrained)
    results["next_word_pretrained"] = guess_next_word(tokenizer, pretrained)
    # These two don't know when to stop, so give them more room for the answer.
    results["untrained"] = test_model("untrained", tokenizer, untrained, mouse_answer_length=60)
    results["after_step_1"] = test_model("after_step_1", tokenizer, pretrained, mouse_answer_length=60)
    del untrained, pretrained   # free the memory

    for name in ("after_step_2", "after_step_3", "after_step_4"):
        model = load_checkpoint(name).eval()
        results[name] = test_model(name, tokenizer, model)
        if name == "after_step_3":
            torch.manual_seed(3)
            results["tries_before_practice"] = [
                {"question": question, "right_answer": right_answer,
                 "tries": answer_questions(tokenizer, model, [question] * 8, randomness=1.1)}
                for question, right_answer in PRACTICE_QUESTIONS]
    save_results("final_exam", results)


if __name__ == "__main__":
    main()
