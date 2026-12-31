"""The questions and example answers that GPT-2 trains on, and the rule that plays the person."""
import random

# Everyday questions: (question, short answer, full answer). We wrote them for this video.
EVERYDAY_QUESTIONS = [
    ("What is the capital of Japan?", "Tokyo.", "The capital of Japan is Tokyo."),
    ("What color do you get when you mix blue and yellow?", "Green.", "Blue and yellow make green."),
    ("How do I turn off the sound on my phone?", "Use the volume button.", "Press the volume button down until the sound is off."),
    ("What is the opposite of hot?", "Cold.", "The opposite of hot is cold."),
    ("Can cats see in the dark?", "Better than people.", "Cats can see in very little light, much better than people."),
    ("How do I boil an egg?", "Eight minutes in hot water.", "Put the egg in boiling water for about eight minutes."),
    ("What does a baker do?", "Bakes bread.", "A baker makes bread and cakes."),
    ("Why is my laptop so slow?", "Too many programs.", "Your laptop may have too many programs open. Close a few and restart it."),
    ("What is the largest ocean?", "The Pacific.", "The largest ocean is the Pacific Ocean."),
    ("Give me a name for a black cat.", "Shadow.", "You could call your cat Shadow."),
    ("What do bees make?", "Honey.", "Bees make honey."),
    ("How do I clean a keyboard?", "Use a soft brush.", "Turn the keyboard upside down and clean it with a soft brush."),
    ("Which month comes after March?", "April.", "The month after March is April."),
    ("What is a good gift for a gardener?", "A plant.", "A new plant or good gloves are a nice gift for a gardener."),
    ("Why do leaves fall in autumn?", "To save water.", "Trees drop their leaves to save water in winter."),
    ("How do I save a file?", "Press Control and S.", "Press Control and S to save your file."),
    ("What is the freezing point of water in Celsius?", "Zero.", "Water freezes at zero degrees Celsius."),
    ("Can I put a pan in the dishwasher?", "Check the label.", "Look at the label first. Many pans should be washed by hand."),
    ("What language do people speak in Brazil?", "Portuguese.", "People in Brazil speak Portuguese."),
    ("What should I wear in the rain?", "A raincoat.", "Wear a raincoat and shoes that keep your feet dry."),
    ("Who wrote Romeo and Juliet?", "Shakespeare.", "William Shakespeare wrote Romeo and Juliet."),
    ("How do I make tea?", "Hot water and a tea bag.", "Put a tea bag in hot water and wait three minutes."),
    ("What is the first letter of the alphabet?", "A.", "The first letter of the alphabet is A."),
    ("Where do penguins live?", "In the south.", "Most penguins live in the southern half of the world."),
    ("My screen is black. What should I do?", "Check the cable.", "Check the cable first, then hold the power button for ten seconds."),
    ("What is a synonym for happy?", "Glad.", "Another word for happy is glad."),
    ("Is a tomato a fruit?", "Yes.", "Yes, a tomato is a fruit, but we cook it like a vegetable."),
    ("What do I need to paint a wall?", "Paint and a roller.", "You need paint, a roller and tape for the edges."),
    ("What is the closest star to Earth?", "The sun.", "The closest star to Earth is the sun."),
    ("How can I sleep better?", "Go to bed on time.", "Go to bed at the same time every day and keep the room dark."),
    ("What is the capital of Italy?", "Rome.", "The capital of Italy is Rome."),
    ("What animal gives us wool?", "Sheep.", "We get wool from sheep."),
    ("How do I write a good email?", "Keep it short.", "Keep it short, and say what you need in the first sentence."),
    ("Which planet has rings?", "Saturn.", "Saturn is the planet with the famous rings."),
    ("What can I cook with rice?", "Fried rice.", "You can cook fried rice with eggs and vegetables."),
    ("What is the past tense of go?", "Went.", "The past tense of go is went."),
    ("How do I find a lost phone?", "Call it.", "Call your phone from another phone and listen for it."),
    ("What is ice made of?", "Water.", "Ice is frozen water."),
    ("Do fish sleep?", "Yes.", "Yes, most fish rest, but they do not close their eyes."),
    ("What does a doctor use to hear your heart?", "A stethoscope.", "A doctor uses a stethoscope to hear your heart."),
    ("What should I pack for the beach?", "A towel.", "Pack a towel, water and sun cream."),
    ("Which season is the coldest?", "Winter.", "Winter is the coldest season."),
    ("How do I remove a coffee stain?", "Cold water and soap.", "Wash the stain with cold water and a little soap."),
    ("What is the tallest animal?", "The giraffe.", "The tallest animal is the giraffe."),
    ("What is a safe password?", "A long one.", "A safe password is long and is only used once."),
    ("Where does milk come from?", "Cows.", "Most milk comes from cows."),
    ("What is the opposite of early?", "Late.", "The opposite of early is late."),
    ("How do I water a cactus?", "Not often.", "Water a cactus only when the soil is dry."),
    ("What do you call a baby dog?", "A puppy.", "A baby dog is called a puppy."),
    ("What is the capital of Canada?", "Ottawa.", "The capital of Canada is Ottawa."),
    ("Why does my bike make noise?", "Dry chain.", "The chain may be dry. Clean it and add some oil."),
    ("What is bread made from?", "Flour and water.", "Bread is made from flour, water, salt and yeast."),
    ("What do I say to a new neighbor?", "Hello.", "Say hello and tell them your name."),
    ("Which bird cannot fly?", "The ostrich.", "The ostrich is a bird that cannot fly."),
    ("How do I fix a flat tire?", "Patch it.", "Take the tire off, find the hole and put a patch on it."),
    ("What is the color of an emerald?", "Green.", "An emerald is green."),
]

# Things we count: (one, many, what it needs).
# Mice are NOT here. They only appear in the exam, so the model can't simply remember the answer.
COUNTING_THINGS = [
    ("remote", "remotes", "batteries"), ("flashlight", "flashlights", "batteries"),
    ("toy car", "toy cars", "batteries"), ("wall clock", "wall clocks", "batteries"),
    ("camera", "cameras", "batteries"), ("desk", "desks", "screws"), ("chair", "chairs", "screws"),
    ("shelf", "shelves", "screws"), ("lamp", "lamps", "bulbs"), ("server", "servers", "fans"),
    ("cake", "cakes", "eggs"), ("jacket", "jackets", "buttons"), ("wagon", "wagons", "wheels"),
    ("table", "tables", "chairs"), ("box", "boxes", "labels"), ("printer", "printers", "cables"),
    ("kite", "kites", "strings"), ("tent", "tents", "poles"),
]

# Three ways to ask the same counting question.
QUESTION_SHAPES = [
    "A {one} runs on {each} {parts}. How many {parts} do you need for {count} {many}?",
    "One {one} needs {each} {parts}. How many {parts} do you need for {count} {many}?",
    "Every {one} takes {each} {parts}. I have {count} {many}. How many {parts} do I need?",
]

COUNTS = range(3, 13)      # how many things, for example 7 mice
PARTS_EACH = range(2, 7)   # how many parts each one needs, for example 2 batteries

# The examples answer in four styles, so the model has no favourite style after step 2.
STYLES = ["curt", "plain", "friendly", "grumpy"]
FRIENDLY_START = "Happy to help!"
GRUMPY_START = "Easy."


def make_question(shape, thing, count, each):
    """Fill in one question. Returns the question, its right answer and what we count."""
    one, many, parts = thing
    text = shape.format(one=one, many=many, parts=parts, count=count, each=each)
    return {"question": text, "right_answer": count * each, "parts": parts}


def random_counting_question(rng):
    thing = rng.choice(COUNTING_THINGS)
    count = rng.choice(COUNTS)
    each = rng.choice(PARTS_EACH)
    return make_question(rng.choice(QUESTION_SHAPES), thing, count, each)


def in_style(style, short_answer, full_answer):
    if style == "curt":
        return short_answer
    if style == "plain":
        return full_answer
    if style == "friendly":
        return f"{FRIENDLY_START} {full_answer}"
    return f"{GRUMPY_START} {short_answer}"


def example_answers(seed=0, counting_examples=60):
    """All (question, answer) examples for step 2: every everyday question in every style, plus counting."""
    rng = random.Random(seed)
    examples = []
    for question, short_answer, full_answer in EVERYDAY_QUESTIONS:
        for style in STYLES:
            examples.append((question, in_style(style, short_answer, full_answer)))
    for _ in range(counting_examples):
        item = random_counting_question(rng)
        number, parts = item["right_answer"], item["parts"]
        answer = in_style(rng.choice(STYLES), f"{number}.", f"You need {number} {parts}.")
        examples.append((item["question"], answer))
    rng.shuffle(examples)
    return examples


def how_much_the_person_likes(answer):
    """The rule that plays the person in step 3.

    It likes friendly, complete sentences. It does NOT check the maths. That is the point:
    the model learns what the person likes, not what is right.
    """
    words = len(answer.split())
    points = 0.0
    if answer.startswith(FRIENDLY_START):
        points += 2
    if answer.startswith(GRUMPY_START):
        points -= 2
    if words >= 4:
        points += 1
    if words == 0 or words > 30:
        points -= 3
    return points
