"""Step 2: let the drone fly to a landing pad it only knows from a picture.

It was never trained to land. It imagines 512 short flights, does the first move of the best one, looks, and repeats.
"""
import json
import torch
from PIL import Image, ImageDraw
from drone_world import take_picture
from load_model import load_trained_model
from pilot import TEST_FLIGHTS, TEST_SEED, fly_to_pad, new_trips

ZOOM = 12


def save_film(path, pad, file_name):
    """One flight as a small moving picture. The green line marks the pad. The model doesn't see that line."""
    frames = []
    for position in path:
        pixels = (255 - take_picture(position[None])[0, 0] / 1.2 * 215).byte().numpy()
        frame = Image.fromarray(pixels).resize((32 * ZOOM, 32 * ZOOM), Image.NEAREST).convert("RGB")
        x, y = (pad * ZOOM).tolist()
        ImageDraw.Draw(frame).line([x - 40, y + 30, x + 40, y + 30], fill=(46, 158, 107), width=6)
        frames.append(frame)
    frames[0].save(file_name, save_all=True, append_images=frames[1:], duration=300, loop=0)


def main():
    note_taker, predictor = load_trained_model()
    torch.manual_seed(TEST_SEED)
    start, pad = new_trips(TEST_FLIGHTS)
    path, landed = fly_to_pad(start, pad, note_taker, predictor)
    share = landed.float().mean().item()
    print(f"Landed on the pad: {landed.sum().item()} of {TEST_FLIGHTS} flights ({share:.0%}).")
    save_film(path[0], pad[0], "flight.gif")
    json.dump({"flights": TEST_FLIGHTS, "landed": share}, open("step_2_fly_to_the_landing_pad.json", "w"), indent=1)


if __name__ == "__main__":
    main()
