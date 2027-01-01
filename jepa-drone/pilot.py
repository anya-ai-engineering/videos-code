"""The pilot: imagines many flights, compares how they end, and does the first move of the best one."""
import torch
from drone_world import fly, random_moves, random_positions, take_picture

IMAGINED_FLIGHTS = 512
MOVES_AHEAD = 10
MAX_STEPS = 15
LANDED_WITHIN = 2.0        # pixels from the pad that count as landed
SHORTEST_TRIP = 10         # the drone starts at least this far away
TEST_FLIGHTS = 500
TEST_SEED = 123


def new_trips(count):
    """Random start and landing places that are far apart."""
    start, pad = random_positions(4 * count), random_positions(4 * count)
    far_apart = (start - pad).norm(dim=1) > SHORTEST_TRIP
    return start[far_apart][:count], pad[far_apart][:count]


@torch.no_grad()
def imagine(note, goal_note, predictor, moves_ahead=MOVES_AHEAD):
    """Try random plans in the head only. Returns the plans, and how far each one stays from the goal note."""
    drones = len(note)
    plans = random_moves(IMAGINED_FLIGHTS, moves_ahead)
    plans[:IMAGINED_FLIGHTS // 2] = plans[:IMAGINED_FLIGHTS // 2, :1]      # half of them keep going the same way
    imagined = note[:, None].expand(-1, IMAGINED_FLIGHTS, -1)
    distance = 0
    for step in range(moves_ahead):
        moves = plans[None, :, step].expand(drones, -1, -1)
        imagined = predictor(imagined, moves)
        distance = distance + (imagined - goal_note[:, None]).pow(2).sum(2)
    return plans, distance


@torch.no_grad()
def fly_to_pad(start, pad, note_taker, predictor, moves_ahead=MOVES_AHEAD):
    """Fly every drone to its pad. The goal is only a picture of the drone standing there."""
    goal_note = note_taker(take_picture(pad))
    position = start
    path = [position]
    for _ in range(MAX_STEPS):
        note = note_taker(take_picture(position))              # look
        plans, distance = imagine(note, goal_note, predictor, moves_ahead)  # imagine
        best_first_move = plans[distance.argmin(1), 0]
        position = fly(position, best_first_move)              # do one move, then look again
        path.append(position)
    landed = (position - pad).norm(dim=1) < LANDED_WITHIN
    return torch.stack(path, 1), landed


@torch.no_grad()
def fly_without_looking(start, pad, note_taker, predictor):
    """Make one plan at the start, then do all its moves with closed eyes."""
    plans, distance = imagine(note_taker(take_picture(start)), note_taker(take_picture(pad)), predictor)
    best_plan = plans[distance.argmin(1)]
    position = start
    for step in range(MOVES_AHEAD):
        position = fly(position, best_plan[:, step])
    return (position - pad).norm(dim=1) < LANDED_WITHIN
