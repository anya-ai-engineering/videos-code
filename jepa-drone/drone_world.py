"""The tiny world our drone lives in.

The camera sees a 32 x 32 picture: one drone, and eight leaves that jump to a new random place in every picture.
Wind pushes the drone to the right, stronger high up. Nobody tells the model any of this. It only gets the pictures
and the motor commands.
"""
import torch

PICTURE_SIZE = 32
NUMBER_OF_LEAVES = 8
STRONGEST_MOVE = 3.0       # pixels the motors can move the drone in one step
STRONGEST_WIND = 1.2       # pixels the wind adds per step at the very top
EDGE = 3                   # the drone stays this many pixels away from the border

PIXELS = torch.arange(PICTURE_SIZE).float()


def _bump(center, width):
    """A soft one-dimensional bump, used to draw round spots."""
    return torch.exp(-((PIXELS - center[..., None]) ** 2) / (2 * width ** 2))


def take_picture(position, leaves=NUMBER_OF_LEAVES):
    """Draw what the camera sees for a batch of drone positions (x, y). y = 0 is the top."""
    x, y = position[:, 0], position[:, 1]
    # The drone is one wide body and two small rotors above it.
    columns = [_bump(x, 1.6), _bump(x - 2.2, 0.7), _bump(x + 2.2, 0.7)]
    rows = [_bump(y, 0.7), _bump(y - 1, 0.6), _bump(y - 1, 0.6)]
    columns, rows = torch.stack(columns, 1), torch.stack(rows, 1)
    if leaves:
        leaf = torch.rand(len(position), leaves, 2) * PICTURE_SIZE
        columns = torch.cat([columns, _bump(leaf[..., 0], 0.6)], 1)
        rows = torch.cat([rows, _bump(leaf[..., 1], 0.6)], 1)
    picture = torch.bmm(rows.transpose(1, 2), columns)
    return picture.clamp(0, 1.2)[:, None]


def fly(position, move):
    """Move the drone for real: motors plus wind."""
    wind = STRONGEST_WIND * (1 - position[:, 1] / PICTURE_SIZE)
    new_x = position[:, 0] + move[:, 0] + wind
    new_y = position[:, 1] + move[:, 1]
    return torch.stack([new_x, new_y], 1).clamp(EDGE, PICTURE_SIZE - 1 - EDGE)


def random_positions(count):
    return torch.rand(count, 2) * (PICTURE_SIZE - 1 - 2 * EDGE) + EDGE


def random_moves(*shape):
    return (torch.rand(*shape, 2) * 2 - 1) * STRONGEST_MOVE
