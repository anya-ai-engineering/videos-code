"""The two parts of the JEPA, the rule that keeps it honest, and the training loop every step shares.

JEPA = Joint-Embedding Predictive Architecture. "Embedding" is the short note: 16 numbers that describe a picture.
"""
import torch
from torch import nn
from drone_world import fly, random_moves, random_positions, take_picture

NOTE_SIZE = 16             # numbers in one note
FLIGHTS_PER_ROUND = 128    # random flights the model sees in one round
STEPS_PER_FLIGHT = 3       # how many moves in a row it has to predict
TRAINING_ROUNDS = 2000
LEARNING_RATE = 1e-3


class NoteTaker(nn.Sequential):
    """Encoder: looks at a picture and writes a short note about it."""

    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 16, 4, 2, 1), nn.GELU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.GELU(),
            nn.Conv2d(32, 32, 4, 2, 1), nn.GELU(),
            nn.Flatten(), nn.Linear(512, 128), nn.GELU(), nn.Linear(128, NOTE_SIZE))


class Predictor(nn.Module):
    """Takes the note about now, plus a move, and predicts the next note."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(NOTE_SIZE + 2, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(),
            nn.Linear(128, NOTE_SIZE))

    def forward(self, note, move):
        return self.layers(torch.cat([note, move], -1))


def penalty_for_equal_notes(notes):
    """Is high when all notes look the same, so the model can't cheat. (The idea comes from a method called VICReg.)"""
    notes = notes - notes.mean(0)
    table = notes.T @ notes / (len(notes) - 1)
    spread = (notes.var(0) + 1e-4).sqrt()
    too_little_spread = torch.relu(1 - spread).mean()
    numbers_that_repeat_each_other = (table - torch.diag(table.diag())).pow(2).sum() / NOTE_SIZE
    return too_little_spread + 0.05 * numbers_that_repeat_each_other


def train(keep_notes_different=True, rounds=TRAINING_ROUNDS, seed=0, after_round=None):
    """Train note taker and predictor together. Returns both, and the last prediction error."""
    torch.manual_seed(seed)
    note_taker, predictor = NoteTaker(), Predictor()
    optimizer = torch.optim.Adam([*note_taker.parameters(), *predictor.parameters()], LEARNING_RATE)
    for round_number in range(rounds + 1):
        if after_round:
            after_round(round_number, note_taker, predictor)
        position = random_positions(FLIGHTS_PER_ROUND)
        real_note = note_taker(take_picture(position))
        imagined_note = real_note
        prediction_error = 0
        penalty = penalty_for_equal_notes(real_note)
        for _ in range(STEPS_PER_FLIGHT):
            move = random_moves(FLIGHTS_PER_ROUND)
            position = fly(position, move)
            imagined_note = predictor(imagined_note, move)
            real_note = note_taker(take_picture(position))
            # The heart of JEPA: compare note with note, never picture with picture.
            prediction_error = prediction_error + (imagined_note - real_note).pow(2).mean() / STEPS_PER_FLIGHT
            penalty = penalty + penalty_for_equal_notes(real_note) / STEPS_PER_FLIGHT
        loss = prediction_error + (penalty if keep_notes_different else 0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return note_taker, predictor, prediction_error.item()


class PositionReader:
    """A ruler for us, not for the model: can the drone's position be read from the notes? Fitted after training."""

    def __init__(self, note_taker):
        with torch.no_grad():
            position = random_positions(2000)
            notes = self._with_one(note_taker(take_picture(position)))
            self.table = torch.linalg.lstsq(notes, position, driver="gelsd").solution
            test_position = random_positions(2000)
            guess = self(note_taker(take_picture(test_position)))
            self.error = (guess - test_position).norm(dim=1).mean().item()
            self.error_when_guessing = (position.mean(0) - test_position).norm(dim=1).mean().item()

    @staticmethod
    def _with_one(notes):
        return torch.cat([notes, torch.ones(*notes.shape[:-1], 1)], -1)

    def __call__(self, notes):
        return self._with_one(notes) @ self.table
