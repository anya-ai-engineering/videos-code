"""Everything the small model is taught after pretraining: example answers, counting questions, and the stand-in judge."""
import random,re
# (question, short answer, full answer) - written for this video
GEN=[
("What is the capital of Japan?","Tokyo.","The capital of Japan is Tokyo."),
("What color do you get when you mix blue and yellow?","Green.","Blue and yellow make green."),
("How do I turn off the sound on my phone?","Use the volume button.","Press the volume button down until the sound is off."),
("What is the opposite of hot?","Cold.","The opposite of hot is cold."),
("Can cats see in the dark?","Better than people.","Cats can see in very little light, much better than people."),
("How do I boil an egg?","Eight minutes in hot water.","Put the egg in boiling water for about eight minutes."),
("What does a baker do?","Bakes bread.","A baker makes bread and cakes."),
("Why is my laptop so slow?","Too many programs.","Your laptop may have too many programs open. Close a few and restart it."),
("What is the largest ocean?","The Pacific.","The largest ocean is the Pacific Ocean."),
("Give me a name for a black cat.","Shadow.","You could call your cat Shadow."),
("What do bees make?","Honey.","Bees make honey."),
("How do I clean a keyboard?","Use a soft brush.","Turn the keyboard upside down and clean it with a soft brush."),
("Which month comes after March?","April.","The month after March is April."),
("What is a good gift for a gardener?","A plant.","A new plant or good gloves are a nice gift for a gardener."),
("Why do leaves fall in autumn?","To save water.","Trees drop their leaves to save water in winter."),
("How do I save a file?","Press Control and S.","Press Control and S to save your file."),
("What is the freezing point of water in Celsius?","Zero.","Water freezes at zero degrees Celsius."),
("Can I put a pan in the dishwasher?","Check the label.","Look at the label first. Many pans should be washed by hand."),
("What language do people speak in Brazil?","Portuguese.","People in Brazil speak Portuguese."),
("What should I wear in the rain?","A raincoat.","Wear a raincoat and shoes that keep your feet dry."),
("Who wrote Romeo and Juliet?","Shakespeare.","William Shakespeare wrote Romeo and Juliet."),
("How do I make tea?","Hot water and a tea bag.","Put a tea bag in hot water and wait three minutes."),
("What is the first letter of the alphabet?","A.","The first letter of the alphabet is A."),
("Where do penguins live?","In the south.","Most penguins live in the southern half of the world."),
("My screen is black. What should I do?","Check the cable.","Check the cable first, then hold the power button for ten seconds."),
("What is a synonym for happy?","Glad.","Another word for happy is glad."),
("Is a tomato a fruit?","Yes.","Yes, a tomato is a fruit, but we cook it like a vegetable."),
("What do I need to paint a wall?","Paint and a roller.","You need paint, a roller and tape for the edges."),
("What is the closest star to Earth?","The sun.","The closest star to Earth is the sun."),
("How can I sleep better?","Go to bed on time.","Go to bed at the same time every day and keep the room dark."),
("What is the capital of Italy?","Rome.","The capital of Italy is Rome."),
("What animal gives us wool?","Sheep.","We get wool from sheep."),
("How do I write a good email?","Keep it short.","Keep it short, and say what you need in the first sentence."),
("Which planet has rings?","Saturn.","Saturn is the planet with the famous rings."),
("What can I cook with rice?","Fried rice.","You can cook fried rice with eggs and vegetables."),
("What is the past tense of go?","Went.","The past tense of go is went."),
("How do I find a lost phone?","Call it.","Call your phone from another phone and listen for it."),
("What is ice made of?","Water.","Ice is frozen water."),
("Do fish sleep?","Yes.","Yes, most fish rest, but they do not close their eyes."),
("What does a doctor use to hear your heart?","A stethoscope.","A doctor uses a stethoscope to hear your heart."),
("What should I pack for the beach?","A towel.","Pack a towel, water and sun cream."),
("Which season is the coldest?","Winter.","Winter is the coldest season."),
("How do I remove a coffee stain?","Cold water and soap.","Wash the stain with cold water and a little soap."),
("What is the tallest animal?","The giraffe.","The tallest animal is the giraffe."),
("What is a safe password?","A long one.","A safe password is long and is only used once."),
("Where does milk come from?","Cows.","Most milk comes from cows."),
("What is the opposite of early?","Late.","The opposite of early is late."),
("How do I water a cactus?","Not often.","Water a cactus only when the soil is dry."),
("What do you call a baby dog?","A puppy.","A baby dog is called a puppy."),
("What is the capital of Canada?","Ottawa.","The capital of Canada is Ottawa."),
("Why does my bike make noise?","Dry chain.","The chain may be dry. Clean it and add some oil."),
("What is bread made from?","Flour and water.","Bread is made from flour, water, salt and yeast."),
("What do I say to a new neighbor?","Hello.","Say hello and tell them your name."),
("Which bird cannot fly?","The ostrich.","The ostrich is a bird that cannot fly."),
("How do I fix a flat tire?","Patch it.","Take the tire off, find the hole and put a patch on it."),
("What is the color of an emerald?","Green.","An emerald is green."),
]
# things: (one, many, what it takes). The mouse question is NOT here: the model never trains on it.
THINGS=[("remote","remotes","batteries"),("flashlight","flashlights","batteries"),("toy car","toy cars","batteries"),("wall clock","wall clocks","batteries"),("camera","cameras","batteries"),
("desk","desks","screws"),("chair","chairs","screws"),("shelf","shelves","screws"),("lamp","lamps","bulbs"),("server","servers","fans"),("cake","cakes","eggs"),("jacket","jackets","buttons"),("wagon","wagons","wheels"),("table","tables","chairs"),("box","boxes","labels"),("printer","printers","cables"),("kite","kites","strings"),("tent","tents","poles")]
TPL=["A {o} runs on {b} {w}. How many {w} do you need for {a} {m}?","One {o} needs {b} {w}. How many {w} do you need for {a} {m}?","Every {o} takes {b} {w}. I have {a} {m}. How many {w} do I need?"]
HERO="A wireless mouse runs on 2 batteries. How many batteries do you need for 6 mice?"
NEWT=[("wireless mouse","mice","batteries"),("wireless keyboard","keyboards","batteries"),("game controller","controllers","batteries"),("smoke alarm","smoke alarms","batteries"),("robot","robots","wheels"),("cabinet","cabinets","screws")]  # exam only
A=range(3,13);B=range(2,7)
def count_q(r,things=THINGS,tpl=TPL):
    o,m,w=r.choice(things);a,b=r.choice(A),r.choice(B);return dict(q=r.choice(tpl).format(o=o,m=m,w=w,a=a,b=b),a=a,b=b,w=w,n=a*b)
def exam():
    return [dict(q=TPL[0].format(o=o,m=m,w=w,a=a,b=b),a=a,b=b,w=w,n=a*b) for o,m,w in NEWT for a in A for b in B]   # 300 questions
STY=['curt','plain','friendly','grumpy']
def style(s,short,full):
    return dict(curt=short,plain=full,friendly='Happy to help! '+full,grumpy='Easy. '+short)[s]
def demos(seed=0,n_count=60):
    r=random.Random(seed);D=[]
    for q,s,f in GEN:
        for st in STY:D.append((q,style(st,s,f)))
    for _ in range(n_count):
        c=count_q(r);D.append((c['q'],style(r.choice(STY),f"{c['n']}.",f"You need {c['n']} {c['w']}.")))
    r.shuffle(D);return D
def number(t):
    m=re.search(r'\d+',t);return int(m[0]) if m else None
# the stand-in for a person who compares two answers. It likes friendly, complete sentences. It does NOT check the maths.
def liking(t):
    s=0.
    if t.startswith('Happy to help!'):s+=2
    if t.startswith('Easy.'):s-=2
    if len(t.split())>=4:s+=1
    if not t.strip() or len(t.split())>30:s-=3
    return s
