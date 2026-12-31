# The last seat

A ticket shop has one seat left, and three people want it at the same time. Can it be sold twice?

This small script tries every possible order of their steps and checks three rules in every situation. It is the experiment from the AI Engineering with Anya video [Software engineering in 2027: 5 AI predictions](https://www.youtube.com/watch?v=iggs3zLdGBY).

## Run it

```
python3 last_seat.py
```

No packages needed. It finishes in less than a second.

## The rules

1. A seat is never sold to two people.
2. Nobody pays without getting a seat.
3. A seat never gets stuck: if nobody buys it, it becomes free again.

## What you see

| Version | Simple test | Checker |
| --- | --- | --- |
| 1. Look first, hold later | passes | rule 1 breaks: sold twice (702 possible orders) |
| 2. Look and hold in one step | passes | rules 1 and 2 hold, but rule 3 breaks: the seat gets stuck |
| 3. The hold runs out after a while | passes | rule 2 breaks: somebody pays without getting a seat |
| 4. Paying checks the hold first | passes | all three rules hold in all 81 situations |

For every broken rule, it prints the exact steps that lead there.

## Try your own

Change `BUYERS` from 3 to 4, or add a rule of your own in `broken_rule`.

## Good to know

- This is a small teaching model, not a real shop. It checks the model, not real payment code.
- The checker only checks the rules you give it. That is the point of the video.
- For real systems, look at tools like TLA+, Alloy or Lean.

Code: MIT license.
