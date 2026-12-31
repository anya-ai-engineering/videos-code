# A mini model, trained from zero

This is the first step of how an AI learns, small enough to watch on your own computer. The model starts as 10 million random numbers. It reads English Wikipedia text, guesses the next piece of text, and gets corrected a little after every guess. Nothing else happens.

## What you see

We let it continue the words "The city" as it learns:

| Corrections | Error | What it writes |
| --- | --- | --- |
| 0 | 9.5 | The city ever ninthret estimateris stress Armstrongfa fire although declared |
| 100 | 6.3 | The city, the final of the final of her episode of the film of the , the Song episode. |
| 1,000 | 4.8 | The city in 1878, it became the second year of the Minnesota Territory. |
| 2,000 | 4.2 | The city of Westminster, Pennsylvania, and Wisconsin, it continues to be used in Britain's early 1960s |

First noise, then common words, then something that sounds like Wikipedia. It sounds right, but it isn't true. The model learned how text looks, not which facts are correct.

These are single samples that we picked. All of them are in [results/train_mini_model.json](results/train_mini_model.json).

## Run it

```
git clone https://github.com/anya-ai-engineering/videos-code
cd videos-code/how-ai-learns
pip install -r requirements.txt
cd mini-model-from-zero
curl -O https://s3.amazonaws.com/fast-ai-nlp/wikitext-2.tgz
tar xzf wikitext-2.tgz
python train_mini_model.py
```

It takes about 10 minutes on a computer with 4 processor cores, without a graphics card.

## Try your own

At the top of `train_mini_model.py`:

- Set `CORRECTIONS` to 300 and see how far it gets in two minutes.
- Change `TEXT_LENGTH` from 64 to 16, so it sees less text at once.
- Change `STARTS`, the words that the model continues. Use common words, because the model only knows 12,000 pieces of text.

## Good to know

- The model has 5 layers and 10,026,240 numbers. The text has 2,135,048 pieces.
- It uses the same design as GPT-2, and GPT-2's tokenizer to cut text into pieces. No trained numbers from GPT-2 go in.
- It only does this first step. The later steps, on a bigger model, are in [gpt2-training](../gpt2-training).
- The error is an average over the text of one step. Lower is better.
