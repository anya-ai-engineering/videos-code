"""A tiny model checker for a ticket shop with one seat left.

Several buyers act at the same time. We try EVERY possible order of their
steps and check three rules in every situation we can reach:

  1. A seat is never sold to two people.
  2. Nobody pays without getting a seat.
  3. A seat never gets stuck: if nobody buys it, it becomes free again.

Rules 1 and 2 can break in any single situation. Rule 3 is checked when
nothing more can happen: the seat must not still be on hold.

No packages needed. Run:  python3 last_seat.py
"""
from collections import deque

BUYERS = 3

# state = (holder, steps)     holder: which buyer has the seat on hold, or None
# steps of one buyer: start, saw_free, holding, charged, done, refused, left
# "paid without a seat" is the step  no_seat


def moves(state, version):
    """Everything that could happen next: (what happens, new state)."""
    holder, steps = state

    def go(i, step, new_holder=holder):
        return (new_holder, steps[:i] + (step,) + steps[i + 1:])

    taken = holder is not None or "done" in steps
    for i, step in enumerate(steps):
        who = ["Anna", "Ben", "Cleo", "Dan", "Eva"][i]
        if step == "start":
            if version == 1:  # first look, then (later) hold: two separate steps
                yield (f"{who} looks: seat is " + ("taken" if taken else "free"),
                       go(i, "refused" if taken else "saw_free"))
            elif taken:
                yield f"{who} is told: sold out", go(i, "refused")
            else:  # look and hold in one single step
                yield f"{who} holds the seat", go(i, "holding", i)
        elif step == "saw_free":
            yield f"{who} holds the seat", go(i, "holding", i)
        elif step == "holding":
            if version == 1:
                yield f"{who} pays and gets the seat", go(i, "done", None)
            elif version == 2:
                yield f"{who} pays and gets the seat", go(i, "done", None)
                yield f"{who} closes the page", go(i, "left")
            elif version == 3:  # the hold can run out, but paying doesn't check it
                if holder == i:
                    yield f"{who} pays and gets the seat", go(i, "done", None)
                    yield f"{who}'s hold runs out", go(i, "holding", None)
                else:
                    yield f"{who} pays, but the hold is gone", go(i, "no_seat")
            elif version == 4:  # paying checks the hold first
                if holder == i:
                    yield f"{who} pays and gets the seat", go(i, "done", None)
                    yield f"{who}'s hold runs out", go(i, "holding", None)
                else:
                    yield f"{who} is told: your hold ran out", go(i, "refused")


def broken_rule(state, finished, rules):
    holder, steps = state
    if 1 in rules and steps.count("done") > 1:
        return "Rule 1 broken: the seat was sold twice"
    if 2 in rules and "no_seat" in steps:
        return "Rule 2 broken: somebody paid without getting a seat"
    if 3 in rules and finished and holder is not None:
        return "Rule 3 broken: nobody bought the seat, but it is still on hold"
    return None


def check(version, rules, buyers=BUYERS):
    """Visit every reachable situation. Returns (situations, problem, story)."""
    first = (None, ("start",) * buyers)
    came_from = {first: None}
    queue = deque([first])
    while queue:
        state = queue.popleft()
        nexts = list(moves(state, version))
        problem = broken_rule(state, not nexts, rules)
        if problem:
            story = []
            while came_from[state]:
                state, text = came_from[state]
                story.append(text)
            return len(came_from), problem, story[::-1]
        for text, new in nexts:
            if new not in came_from:
                came_from[new] = (state, text)
                queue.append(new)
    return len(came_from), None, []


def orders(version, buyers=BUYERS):
    """How many different orders of events are there, from start to finish?"""
    memo = {}

    def count(state):
        if state not in memo:
            nexts = [s for _, s in moves(state, version)]
            memo[state] = sum(map(count, nexts)) if nexts else 1
        return memo[state]

    return count((None, ("start",) * buyers))


def normal_test(version, buyers=BUYERS):
    """What a simple test does: one buyer after the other, everybody pays."""
    state = (None, ("start",) * buyers)
    for i in range(buyers):
        while True:
            mine = [s for t, s in moves(state, version)
                    if s[1][i] != state[1][i]]
            if not mine:
                break
            state = mine[0]
    return broken_rule(state, True, {1, 2, 3}) is None


if __name__ == "__main__":
    runs = [
        (1, "look first, hold later", {1, 2}),
        (2, "look and hold in one step", {1, 2}),
        (2, "same code, with the forgotten rule 3", {1, 2, 3}),
        (3, "the hold runs out after a while", {1, 2, 3}),
        (4, "and paying checks the hold first", {1, 2, 3}),
    ]
    for version, name, rules in runs:
        n, problem, story = check(version, rules)
        print(f"\nVersion {version}: {name}")
        print(f"  simple test, one buyer at a time: "
              f"{'pass' if normal_test(version) else 'FAIL'}")
        print(f"  rules checked: {sorted(rules)}, "
              f"possible orders: {orders(version):,}")
        if problem:
            print(f"  {problem}")
            for k, text in enumerate(story, 1):
                print(f"    {k}. {text}")
        else:
            print(f"  All rules hold in all {n} situations.")
