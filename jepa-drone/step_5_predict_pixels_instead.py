"""Step 5: the other way. Same note taker and predictor, but now the model has to paint the next picture, pixel by pixel.

The leaves can't be predicted, and they fill more of the picture than the drone. See what the model paints.
"""
import json
import torch
from PIL import Image
from torch import nn
from drone_world import fly, random_moves, random_positions, take_picture
from pilot import TEST_FLIGHTS, TEST_SEED, fly_to_pad, new_trips
from world_model import (FLIGHTS_PER_ROUND, LEARNING_RATE, NOTE_SIZE, STEPS_PER_FLIGHT, TRAINING_ROUNDS,
                         NoteTaker, PositionReader, Predictor)


class Painter(nn.Sequential):
    """Turns a note back into a picture."""

    def __init__(self):
        super().__init__(
            nn.Linear(NOTE_SIZE, 128), nn.GELU(), nn.Linear(128, 512), nn.GELU(), nn.Unflatten(1, (32, 4, 4)),
            nn.ConvTranspose2d(32, 32, 4, 2, 1), nn.GELU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.GELU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1))


def train_painter(rounds=TRAINING_ROUNDS, leaves=8):
    torch.manual_seed(0)
    note_taker, predictor, painter = NoteTaker(), Predictor(), Painter()
    parameters = [*note_taker.parameters(), *predictor.parameters(), *painter.parameters()]
    optimizer = torch.optim.Adam(parameters, LEARNING_RATE)
    for _ in range(rounds + 1):
        position = random_positions(FLIGHTS_PER_ROUND)
        note = note_taker(take_picture(position, leaves))
        loss = 0
        for _ in range(STEPS_PER_FLIGHT):
            move = random_moves(FLIGHTS_PER_ROUND)
            position = fly(position, move)
            note = predictor(note, move)
            # Here we compare picture with picture, so every leaf counts.
            loss = loss + (painter(note) - take_picture(position, leaves)).pow(2).mean() / STEPS_PER_FLIGHT
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return note_taker, predictor, painter, loss.item()


def main():
    print("Training the painter. This takes a little longer than step 1.")
    note_taker, predictor, painter, painting_error = train_painter()
    reader = PositionReader(note_taker)
    torch.manual_seed(TEST_SEED)
    _, landed = fly_to_pad(*new_trips(TEST_FLIGHTS), note_taker, predictor)
    share = landed.float().mean().item()
    with torch.no_grad():
        position, move = random_positions(1), random_moves(1)
        painted = painter(predictor(note_taker(take_picture(position)), move))
        real = take_picture(fly(position, move))
    side_by_side = torch.cat([real[0, 0], torch.zeros(32, 2), painted[0, 0]], 1)
    Image.fromarray((255 - side_by_side.clamp(0, 1.2) / 1.2 * 215).byte().numpy()).resize((66 * 12, 32 * 12), 0).save("real_and_painted.png")
    json.dump({"painting_error": painting_error, "position_error_in_pixels": reader.error, "landed": share},
              open("step_5_predict_pixels_instead.json", "w"), indent=1)
    print(f"Position is {reader.error:.2f} pixels off, and {share:.1%} of the flights land. See real_and_painted.png.")


if __name__ == "__main__":
    main()
