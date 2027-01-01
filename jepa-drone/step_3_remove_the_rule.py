"""Step 3: train the same model without the rule that notes must differ, and watch it cheat.

The prediction error becomes almost zero, because every picture gets the same note. This is called collapse.
"""
import json
import torch
from pilot import TEST_FLIGHTS, TEST_SEED, fly_to_pad, new_trips
from world_model import PositionReader, train


def main():
    print("Training again, without the rule. This takes about as long as step 1.")
    note_taker, predictor, prediction_error = train(keep_notes_different=False)
    reader = PositionReader(note_taker)
    torch.manual_seed(TEST_SEED)
    _, landed = fly_to_pad(*new_trips(TEST_FLIGHTS), note_taker, predictor)
    share = landed.float().mean().item()
    results = {
        "prediction_error": prediction_error,
        "position_error_in_pixels": reader.error,
        "position_error_when_guessing": reader.error_when_guessing,
        "landed": share,
    }
    json.dump(results, open("step_3_remove_the_rule.json", "w"), indent=1)
    print(f"Prediction error: {prediction_error:.7f}. That looks perfect.")
    print(f"But the position is {reader.error:.2f} pixels off (blind guessing: {reader.error_when_guessing:.2f}), "
          f"and only {share:.1%} of the flights land.")


if __name__ == "__main__":
    main()
