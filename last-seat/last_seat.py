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
from typing import NamedTuple, Optional

BUYERS = 3   # try 4
NAMES = ["Anna", "Ben", "Cleo", "Dan", "Eva"]

# Where one buyer can be.
START = "start"
SAW_FREE_SEAT = "saw a free seat"
HOLDS_SEAT = "holds the seat"        # or did, until the hold ran out
GOT_SEAT = "paid and got the seat"
PAID_FOR_NOTHING = "paid without getting a seat"
REFUSED = "was refused"
LEFT = "closed the page"


class Situation(NamedTuple):
    """One moment in the shop."""
    holder: Optional[int]   # which buyer has the seat on hold, or None
    places: tuple           # where each buyer is

    def after(self, buyer, new_place, holder):
        """The situation after one buyer took one step."""
        places = self.places[:buyer] + (new_place,) + self.places[buyer + 1:]
        return Situation(holder, places)

    def seat_is_taken(self):
        return self.holder is not None or GOT_SEAT in self.places


def first_situation(buyers):
    return Situation(holder=None, places=(START,) * buyers)


# ---- The four versions of the shop ----
# Each function says what one buyer can do next. It gives pairs: (what happens, the new situation).

def look_first_hold_later(now, buyer):
    """Version 1. Looking and holding are two steps, so another buyer can come in between."""
    name, place = NAMES[buyer], now.places[buyer]
    if place == START:
        if now.seat_is_taken():
            yield f"{name} looks: seat is taken", now.after(buyer, REFUSED, now.holder)
        else:
            yield f"{name} looks: seat is free", now.after(buyer, SAW_FREE_SEAT, now.holder)
    elif place == SAW_FREE_SEAT:
        yield f"{name} holds the seat", now.after(buyer, HOLDS_SEAT, holder=buyer)
    elif place == HOLDS_SEAT:
        yield f"{name} pays and gets the seat", now.after(buyer, GOT_SEAT, holder=None)


def try_to_hold(now, buyer):
    """Looking and holding in one single step. Versions 2, 3 and 4 all start like this."""
    name = NAMES[buyer]
    if now.seat_is_taken():
        yield f"{name} is told: sold out", now.after(buyer, REFUSED, now.holder)
    else:
        yield f"{name} holds the seat", now.after(buyer, HOLDS_SEAT, holder=buyer)


def look_and_hold_together(now, buyer):
    """Version 2. Nobody can come in between, but a buyer who leaves keeps the seat on hold."""
    name, place = NAMES[buyer], now.places[buyer]
    if place == START:
        yield from try_to_hold(now, buyer)
    elif place == HOLDS_SEAT:
        yield f"{name} pays and gets the seat", now.after(buyer, GOT_SEAT, holder=None)
        yield f"{name} closes the page", now.after(buyer, LEFT, now.holder)


def pay_or_lose_the_hold(now, buyer):
    """While the hold is still there, a buyer can pay, or wait too long. Used by versions 3 and 4."""
    name = NAMES[buyer]
    yield f"{name} pays and gets the seat", now.after(buyer, GOT_SEAT, holder=None)
    yield f"{name}'s hold runs out", now.after(buyer, HOLDS_SEAT, holder=None)


def hold_runs_out(now, buyer):
    """Version 3. The hold ends after a while, but paying doesn't check if it is still there."""
    name, place = NAMES[buyer], now.places[buyer]
    if place == START:
        yield from try_to_hold(now, buyer)
    elif place == HOLDS_SEAT:
        if now.holder == buyer:
            yield from pay_or_lose_the_hold(now, buyer)
        else:
            yield f"{name} pays, but the hold is gone", now.after(buyer, PAID_FOR_NOTHING, now.holder)


def paying_checks_the_hold(now, buyer):
    """Version 4. Like version 3, but without a hold the shop doesn't take the money."""
    name, place = NAMES[buyer], now.places[buyer]
    if place == START:
        yield from try_to_hold(now, buyer)
    elif place == HOLDS_SEAT:
        if now.holder == buyer:
            yield from pay_or_lose_the_hold(now, buyer)
        else:
            yield f"{name} is told: your hold ran out", now.after(buyer, REFUSED, now.holder)


def next_steps(now, shop):
    """Everything that could happen next, for all buyers."""
    return [step for buyer in range(len(now.places)) for step in shop(now, buyer)]


# ---- The checker ----

def broken_rule(now, nothing_left_to_do, rules):
    """The first rule that is broken in this situation, or None. Add your own rule here."""
    if 1 in rules and now.places.count(GOT_SEAT) > 1:
        return "Rule 1 broken: the seat was sold twice"
    if 2 in rules and PAID_FOR_NOTHING in now.places:
        return "Rule 2 broken: somebody paid without getting a seat"
    if 3 in rules and nothing_left_to_do and now.holder is not None:
        return "Rule 3 broken: nobody bought the seat, but it is still on hold"
    return None


def steps_that_led_to(situation, came_from):
    """Walk back to the start and collect what happened on the way."""
    story = []
    while came_from[situation] is not None:
        situation, what_happened = came_from[situation]
        story.append(what_happened)
    return story[::-1]


def check_every_situation(shop, rules, buyers=BUYERS):
    """Visit every situation we can reach. Returns (how many we saw, the broken rule, how it happened).

    We visit the nearest situations first, so the story we find is as short as possible.
    """
    start = first_situation(buyers)
    came_from = {start: None}   # for each situation: the one before it, and what happened
    to_visit = deque([start])
    while to_visit:
        now = to_visit.popleft()
        steps = next_steps(now, shop)
        problem = broken_rule(now, nothing_left_to_do=not steps, rules=rules)
        if problem:
            return len(came_from), problem, steps_that_led_to(now, came_from)
        for what_happens, new_situation in steps:
            if new_situation not in came_from:
                came_from[new_situation] = (now, what_happens)
                to_visit.append(new_situation)
    return len(came_from), None, []


def count_orders(shop, buyers=BUYERS):
    """How many different orders of events are there, from start to finish?"""
    already_counted = {}   # many orders pass through the same situation, so we count it only once

    def orders_from(now):
        if now not in already_counted:
            steps = next_steps(now, shop)
            already_counted[now] = sum(orders_from(new) for _, new in steps) if steps else 1
        return already_counted[now]

    return orders_from(first_situation(buyers))


def simple_test_passes(shop, buyers=BUYERS):
    """What a simple test does: one buyer after the other, and everybody who can pay does."""
    now = first_situation(buyers)
    for buyer in range(buyers):
        while True:
            # Skip steps that change nothing for this buyer, such as a hold that runs out.
            possible = [new for _, new in shop(now, buyer) if new.places[buyer] != now.places[buyer]]
            if not possible:
                break
            now = possible[0]
    return broken_rule(now, nothing_left_to_do=True, rules={1, 2, 3}) is None


# ---- Show the results ----

RUNS = [
    # (version, what it does, the shop, which rules we check)
    (1, "look first, hold later", look_first_hold_later, {1, 2}),
    (2, "look and hold in one step", look_and_hold_together, {1, 2}),
    (2, "same code, with the forgotten rule 3", look_and_hold_together, {1, 2, 3}),
    (3, "the hold runs out after a while", hold_runs_out, {1, 2, 3}),
    (4, "and paying checks the hold first", paying_checks_the_hold, {1, 2, 3}),
]


def show_run(version, description, shop, rules):
    situations, problem, story = check_every_situation(shop, rules)
    print(f"\nVersion {version}: {description}")
    print(f"  simple test, one buyer at a time: {'pass' if simple_test_passes(shop) else 'FAIL'}")
    print(f"  rules checked: {sorted(rules)}, possible orders: {count_orders(shop):,}")
    if problem is None:
        print(f"  All rules hold in all {situations} situations.")
        return
    print(f"  {problem}")
    for number, what_happened in enumerate(story, 1):
        print(f"    {number}. {what_happened}")


def main():
    for run in RUNS:
        show_run(*run)


if __name__ == "__main__":
    main()
