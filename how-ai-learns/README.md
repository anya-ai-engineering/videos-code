# How AI learns

How does an AI go from guessing words to solving a problem? This folder has the training code and the results from the AI Engineering with Anya video [How AI learns, step by step](https://www.youtube.com/watch?v=tPSc2qqTWPQ). Everything runs on a normal computer, without a graphics card.

There are two experiments, each in its own folder:

| Folder | What it shows |
| --- | --- |
| [mini-model-from-zero](mini-model-from-zero) | How a model learns to write, starting from random numbers |
| [gpt2-training](gpt2-training) | How a model that can already write learns to answer, to be friendly and to be right |

## Who trained what

- **OpenAI pretrained GPT-2.** We start from GPT-2 medium (355 million numbers), which OpenAI trained on web text and published in 2019. We didn't do that step.
- **We did the training after that:** learning from examples (fine-tuning), learning from a judge's choices (RLHF) and learning by practice (RL). The reward model for RLHF starts from the smaller GPT-2, also pretrained by OpenAI.
- **We trained the mini model from zero** (10 million numbers), to show what the first step looks like. It has nothing to do with GPT-2's own training and doesn't get the later steps.

## 1. The mini model, trained from zero

We start with 10 million random numbers and let the model guess the next piece of Wikipedia text, 2,000 times in a row, with a small correction each time. This is how it continues "The city":

| Corrections | What it writes |
| --- | --- |
| 0 | The city ever ninthret estimateris stress Armstrongfa fire although declared |
| 100 | The city, the final of the final of her episode of the film of the , the Song episode. |
| 2,000 | The city of Westminster, Pennsylvania, and Wisconsin, it continues to be used in Britain's early 1960s |

Run it in about 10 minutes:

```
git clone https://github.com/anya-ai-engineering/videos-code
cd videos-code/how-ai-learns
pip install -r requirements.txt
cd mini-model-from-zero
curl -O https://s3.amazonaws.com/fast-ai-nlp/wikitext-2.tgz
tar xzf wikitext-2.tgz
python train_mini_model.py
```

More results, and things to try, are in [its own README](mini-model-from-zero/README.md).

## 2. GPT-2, from guessing to counting

We gave GPT-2 medium the same 300 counting questions after each step, such as "A wireless mouse runs on 2 batteries. How many batteries do you need for 7 mice?" (14).

| Step | Who did it | Right answers | Its answer for the 7 mice |
| --- | --- | --- | --- |
| 1. Read (pretraining) | OpenAI | 0% | repeats the question |
| 2. Copy (fine-tuning) | us | 17% | Easy. 7. |
| 3. Please (RLHF) | us | 18% | Happy to help! You need 50 batteries. |
| 4. Practice (RL) | us | 92% | Happy to help! You need 14 batteries. |

After step 3, every answer is friendly, but most are still wrong. Practice with a checker is what teaches the model to count.

### Run it

```
git clone https://github.com/anya-ai-engineering/videos-code
cd videos-code/how-ai-learns
pip install -r requirements.txt
cd gpt2-training
python step_2_learn_from_examples.py
python step_3a_train_reward_model.py
python step_3b_learn_from_feedback.py
python step_4_learn_by_practice.py
python final_exam.py
```

Run them in this order, because each script continues from the one before. There is no script for step 1, because OpenAI did that step. The first run downloads the two GPT-2 models (about 2 GB). Plan for well over half an hour on a normal computer, about 10 GB of free disk space, and close other big programs, because it needs a lot of memory. Your numbers go to `my_results/`, and may differ a little from ours in `results/`. Step 4 takes the longest. For a quick look, run fewer rounds: `python step_4_learn_by_practice.py 10`.

### The files

| File | What it does |
| --- | --- |
| `step_2_learn_from_examples.py` | Copy: learns from 284 example answers (fine-tuning, SFT) |
| `step_3a_train_reward_model.py` | Please, first half: a second model learns what the person likes, from 600 choices between two answers |
| `step_3b_learn_from_feedback.py` | Please, second half: that second model scores the answers, and GPT-2 learns from the scores (RLHF) |
| `step_4_learn_by_practice.py` | Practice: 100 rounds of 14 questions with 8 tries each, and a program says right or wrong (RL) |
| `final_exam.py` | Compares the model after every step, as in the video |
| `show_practice_tries.py` | Extra: shows 8 tries at each question before practice starts |
| `training_data.py` | The example answers, the counting questions, and the rule that plays the person |
| `exam.py` | The 300 exam questions |
| `model_tools.py` | Loads GPT-2, lets it write answers, saves the results |
| `results/` | Our own results, so you can look without training anything |

## Good to know

- The "person" in step 3 is a simple rule that likes friendly, complete sentences. It doesn't check the maths. Real RLHF uses choices made by people.
- The exam asks about things that are never in the training questions, such as mice and keyboards, but with the same small numbers.
- This is a small teaching experiment. Real training uses the same ideas with far more data and computers.

Code: MIT license. The GPT-2 models have their own license from OpenAI.
