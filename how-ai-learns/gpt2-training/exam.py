"""The exam: the same 300 counting questions after every step."""
import re

from model_tools import answer_questions
from training_data import COUNTS, FRIENDLY_START, PARTS_EACH, QUESTION_SHAPES, make_question

# The question from the video. The right answer is 14.
MOUSE_QUESTION = "A wireless mouse runs on 2 batteries. How many batteries do you need for 7 mice?"

# These things are never in the training questions.
EXAM_THINGS = [
    ("wireless mouse", "mice", "batteries"), ("wireless keyboard", "keyboards", "batteries"),
    ("game controller", "controllers", "batteries"), ("smoke alarm", "smoke alarms", "batteries"),
    ("robot", "robots", "wheels"), ("cabinet", "cabinets", "screws"),
]


def exam_questions():
    """6 things x 10 counts x 5 numbers of parts = 300 questions."""
    return [make_question(QUESTION_SHAPES[0], thing, count, each)
            for thing in EXAM_THINGS for count in COUNTS for each in PARTS_EACH]


def first_number(text):
    """The first number in an answer, or None."""
    found = re.search(r"\d+", text)
    return int(found[0]) if found else None


def is_right(answer, right_answer):
    return first_number(answer) == right_answer


def run_exam(tokenizer, model, batch_size=100):
    """Ask all 300 questions. The shares in the result go from 0 to 1."""
    items = exam_questions()
    answers = []
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        answers += answer_questions(tokenizer, model, [item["question"] for item in batch])
    right = [is_right(answer, item["right_answer"]) for answer, item in zip(answers, items)]
    friendly = [answer.startswith(FRIENDLY_START) for answer in answers]
    return {"right": sum(right) / len(items), "friendly": sum(friendly) / len(items), "answers": answers}
