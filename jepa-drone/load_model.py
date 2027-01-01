"""Loads the model that step 1 saved."""
import torch
from world_model import NoteTaker, Predictor


def load_trained_model():
    saved = torch.load("trained_model.pt")
    note_taker, predictor = NoteTaker(), Predictor()
    note_taker.load_state_dict(saved["note_taker"])
    predictor.load_state_dict(saved["predictor"])
    return note_taker, predictor
