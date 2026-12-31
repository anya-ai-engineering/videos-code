# Which mouse?

A hungry mouse runs out of food. A wireless mouse runs out of battery. How does an AI know which mouse you mean?

This small script opens up GPT-2, a real transformer that OpenAI trained and published in 2019, and shows what happens inside. It is the experiment from the AI Engineering with Anya video [Transformers explained in 6 minutes](https://www.youtube.com/watch?v=XcV-IUmlOdk).

## Run it

```
git clone https://github.com/anya-ai-engineering/videos-code
cd videos-code/transformers-which-mouse
pip install -r requirements.txt
python which_mouse.py
```

The first run downloads the model (about 1.5 GB). No GPU needed.

## What you see

| Sentence | Best guess | After hiding the clue word |
| --- | --- | --- |
| The **hungry** mouse had run out of ... | food, 34.4% | food, 0.9% |
| The **wireless** mouse had run out of ... | battery, 32.8% | battery, 1.7% |

It also prints the model's best guess after each of its 24 layers. For the hungry mouse it goes from "the", to "sight", to "patience", and only then to "food".

## Try your own

```
python which_mouse.py "The Colosseum is in the city of" --hide Colosseum
```

Here the best guess is Rome, with 40.2%. Hide "Colosseum" and Rome falls to 0.5%.

Now change one word in a sentence of your own, and see if the guess moves. Often it does, sometimes it hardly changes. Tell us in the video's comments what you found.

## Good to know

- We didn't train this model. We only measure it.
- The guess after each layer is a rough peek, because middle layers aren't trained to answer.
- "Hiding" a word means that no other word can look at it, in any layer.

Code: MIT license. The GPT-2 model has its own license from OpenAI.
