"""Step 4: does it help to imagine more moves ahead, and to look again after every move?

Same model and same flights every time. Only the pilot changes.
"""
import json
import torch
from load_model import load_trained_model
from pilot import TEST_FLIGHTS, TEST_SEED, fly_to_pad, fly_without_looking, new_trips

MOVES_TO_TRY = [1, 3, 5, 10]


def main():
    note_taker, predictor = load_trained_model()
    results = {}
    for moves_ahead in MOVES_TO_TRY:
        torch.manual_seed(TEST_SEED)
        _, landed = fly_to_pad(*new_trips(TEST_FLIGHTS), note_taker, predictor, moves_ahead)
        results[moves_ahead] = landed.float().mean().item()
        print(f"Imagining {moves_ahead} moves ahead: {results[moves_ahead]:.0%} land.")
    torch.manual_seed(TEST_SEED)
    landed = fly_without_looking(*new_trips(TEST_FLIGHTS), note_taker, predictor)
    results["one plan of 10 moves, without looking again"] = landed.float().mean().item()
    print(f"One plan of 10 moves, eyes closed: {landed.float().mean().item():.0%} land.")
    json.dump(results, open("step_4_look_ahead_and_look_again.json", "w"), indent=1)


if __name__ == "__main__":
    main()
