# JEPA drone

Can a drone land on a pad if nobody ever teaches it to land? Yes: it landed in 90% of 500 trips. It only learned what happens next in its small world, and then it imagines 512 short flights before every move.

![One flight](results/flight.gif)

This is the code from the AI Engineering with Anya video about JEPA (joint embedding predictive architecture), an AI design from Yann LeCun. We trained this small model ourselves, from zero. It doesn't use code or weights from Meta or from Yann LeCun, and they have nothing to do with this project.

## The idea in four lines

1. The **note taker** looks at a picture (1,024 pixels) and writes a note (16 numbers).
2. The **predictor** takes the note and a move, and guesses the next note. Nobody paints a picture.
3. One **rule** says that different pictures must get different notes. Without it, the model cheats.
4. The **pilot** gets a picture of the goal, tries 512 flights in notes, does the first move of the best one, and looks again.

## Run it

You need Python 3.10 or newer. No graphics card.

```
pip install -r requirements.txt
python step_1_train_the_world_model.py
python step_2_fly_to_the_landing_pad.py
python step_3_remove_the_rule.py
python step_4_look_ahead_and_look_again.py
python step_5_predict_pixels_instead.py
```

Start with step 1, because steps 2 and 4 use the model it saves. Steps 1 and 3 took us 3 to 4 minutes each, step 5 a little longer, and steps 2 and 4 less than a minute. It runs on a normal computer and needs about 1.5 GB of free disk space, almost all of it for PyTorch.

## What we measured

| Test | Result |
| --- | --- |
| Landed on the pad, 500 trips | 90% |
| Imagining 1, 3, 5 or 10 moves ahead | 18%, 53%, 87%, 90% |
| One plan of 10 moves, without looking again | 20% |
| Without the rule (collapse) | the error is almost zero, and less than 1% land |
| Painting the next picture instead | finds the drone, loses the leaves, and 50% land |

"Landed" means at most 2 pixels away from the pad after 15 moves. Every trip starts at least 10 pixels away. Your numbers can differ a little on another computer.

## What is in the folder

- `drone_world.py`: the world, with one drone, eight jumping leaves and wind
- `world_model.py`: the JEPA, with the note taker, the predictor, the rule and the training
- `pilot.py`: imagines flights in notes and picks the best one
- `load_model.py`: loads the model that step 1 saved
- `step_1_train_the_world_model.py`: trains the model and checks what its notes contain
- `step_2_fly_to_the_landing_pad.py`: flies 500 trips and saves one as `flight.gif`
- `step_3_remove_the_rule.py`: trains without the rule and watches the model cheat
- `step_4_look_ahead_and_look_again.py`: changes how far the pilot imagines, and how often it looks
- `step_5_predict_pixels_instead.py`: trains the other kind of model, which paints the next picture
- `results/`: our numbers and pictures, if you only want to look

## Try this

- Add more leaves: change `NUMBER_OF_LEAVES` in `drone_world.py`, and run steps 1 and 2 again.
- Make the wind stronger: change `STRONGEST_WIND`. When does the drone stop landing?

## What is simplified

- The world is tiny: 32 x 32 pixels, one drone, no speed, no crashes.
- The rule here is a simple one, in the spirit of [VICReg](https://arxiv.org/abs/2105.04906). Big models such as [V-JEPA 2](https://arxiv.org/abs/2506.09985) use other ways to stop collapse.
- Our painter is small, too. It shows the difference, but it doesn't prove that painting is always worse.
- The main numbers come from one training run.

License: MIT
