"""Step 1: train the JEPA on random flights, then ask what its notes contain.

The model is never told where the drone is. We only check afterwards whether the position can be read from its notes.
"""
import json
import torch
from drone_world import random_positions, take_picture
from world_model import PositionReader, train

DRONE_SHIFT = 5.0          # pixels, for the "what does it notice" test


@torch.no_grad()
def what_does_it_notice(note_taker):
    """How much does the note change when only the leaves change, and when the drone moves?"""
    position = random_positions(1000)
    position[:, 0] = position[:, 0].clamp(max=22)
    moved = position + torch.tensor([DRONE_SHIFT, 0.0])
    note = note_taker(take_picture(position))
    only_leaves_changed = (note_taker(take_picture(position)) - note).norm(dim=1).mean().item()
    drone_moved = (note_taker(take_picture(moved)) - note).norm(dim=1).mean().item()
    return only_leaves_changed, drone_moved


def main():
    print("Training on random flights. This takes about 2 to 4 minutes on a laptop.")
    note_taker, predictor, prediction_error = train()
    torch.save({"note_taker": note_taker.state_dict(), "predictor": predictor.state_dict()}, "trained_model.pt")

    reader = PositionReader(note_taker)
    leaves, drone = what_does_it_notice(note_taker)
    results = {
        "prediction_error": prediction_error,
        "position_error_in_pixels": reader.error,
        "position_error_when_guessing": reader.error_when_guessing,
        "note_change_when_only_leaves_change": leaves,
        "note_change_when_drone_moves_5_pixels": drone,
    }
    json.dump(results, open("step_1_train_the_world_model.json", "w"), indent=1)
    print(f"The drone's position can be read from the note, {reader.error:.2f} pixels off "
          f"(blind guessing: {reader.error_when_guessing:.2f}).")
    print(f"New leaves change the note by {leaves:.2f}. Moving the drone changes it by {drone:.2f}.")


if __name__ == "__main__":
    main()
