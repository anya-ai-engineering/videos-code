# How AI learns

How does an AI go from guessing words to solving a problem? This folder has the training code and the results from the AI Engineering with Anya video "How AI learns". It runs on a normal computer, without a graphics card.

## Who trained what

- **OpenAI pretrained GPT-2.** We start from GPT-2 medium (355 million numbers), which OpenAI trained on web text and published in 2019. We didn't do that step.
- **We did the training after that:** learning from examples (fine-tuning), learning from a judge's choices (RLHF) and learning by practice (RL). The reward model for RLHF starts from the smaller GPT-2, also pretrained by OpenAI.
- **We also trained one tiny model from zero** (10 million numbers), to show what the first step looks like. It has nothing to do with GPT-2's own training and doesn't get the later steps.

## What we found

We gave the model the same 300 counting questions after each step, such as "A wireless mouse runs on 2 batteries. How many batteries do you need for 7 mice?" (14).

| Step | Who did it | Right answers | Its answer for the 7 mice |
| --- | --- | --- | --- |
| 1. Read (pretraining) | OpenAI | 0% | repeats the question |
| 2. Copy (fine-tuning) | us | 17% | Easy. 7. |
| 3. Please (RLHF) | us | 18% | Happy to help! You need 50 batteries. |
| 4. Practice (RL) | us | 92% | Happy to help! You need 14 batteries. |

After step 3, every answer is friendly, but most are still wrong. Practice with a checker is what teaches the model to count.

## Run it

```
git clone https://github.com/anya-ai-engineering/videos-code
cd videos-code/how-ai-learns
pip install -r requirements.txt
python sft.py
python rm.py
python rlhf.py
python rl.py
python final.py
```

Run them in this order, because each script continues from the one before. The first run downloads the two GPT-2 models (about 2 GB). Plan for well over half an hour on a normal computer, about 10 GB of free disk space, and close other big programs, because it needs a lot of memory. Your numbers may differ from ours.

For the tiny model from zero, get the Wikipedia text first:

```
curl -O https://s3.amazonaws.com/fast-ai-nlp/wikitext-2.tgz
tar xzf wikitext-2.tgz
python mini.py
```

## The files

| File | What it does |
| --- | --- |
| `data.py` | The example answers, the counting questions, the exam, and the rule that plays the person |
| `lm.py`, `core.py` | Load GPT-2, write answers, run the exam |
| `sft.py` | Step 2, Copy: learns from 284 examples |
| `rm.py` | Step 3, first half: trains the reward model on 600 choices between two answers |
| `rlhf.py` | Step 3, second half: the reward model scores the answers |
| `rl.py` | Step 4, Practice: 100 rounds of 14 questions with 8 tries each, and a program says yes or no |
| `final.py`, `tries.py`, `sft7.py` | The other numbers and answers shown in the video |
| `mini.py` | The tiny model from zero |
| `results/` | Our own results, so you can look without training anything |

## Good to know

- The "person" in step 3 is a simple rule that likes friendly, complete sentences. It doesn't check the maths. Real RLHF uses choices made by people.
- The exam asks about things that are never in the training questions, such as mice and keyboards, but with the same small numbers.
- This is a small teaching experiment. Real training uses the same ideas with far more data and computers.

Code: MIT license. The GPT-2 models have their own license from OpenAI.
