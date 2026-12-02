#!/usr/bin/env python3
"""Sentences to distil ARDY's text encoder on.

    python tools/distill/corpus.py build/distill [--probes build/distill/probes.txt]

Writes train.txt, heldout_sentences.txt (new combinations of words seen in training),
heldout_words.txt (sentences around words kept out of training altogether) and
heldout_words.json (which words those are).  Everything is in ARDY's caption style: one
short sentence about what a body does, mostly beginning "A person".  The probe sentences
(--probes) are never in train.txt.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

# ------------------------------------------------------------------------------------------------
# Words.  Each list is a slot; the families ARDY responds to are all here many times over.
# ------------------------------------------------------------------------------------------------
SUBJECTS = ["A person"] * 14 + ["The person", "A man", "A woman", "Someone", "A human", "A character", "A figure",
            "The man", "The woman", "A guy", "A girl", "A boy", "They", "He", "She", "Person"]

ROLES = """soldier|zombie|warrior|child|woman|man|robot|fashion model|ninja|king|queen|ballet dancer|performer|young lady|
old man|old woman|drunk man|thief|guard|athlete|knight|wizard|mage|monk|priest|beggar|farmer|hunter|archer|assassin|
bandit|pirate|sailor|dancer|boxer|wrestler|gymnast|runner|sprinter|hiker|climber|skater|clown|mime|actor|
toddler|baby|teenager|grandmother|grandfather|giant|dwarf|elf|orc|goblin|troll|ogre|vampire|werewolf|ghost|skeleton|
mummy|monster|alien|cowboy|sheriff|policeman|detective|spy|burglar|prisoner|servant|butler|waiter|nurse|doctor|patient|
drunkard|sleepwalker|penguin|gorilla|monkey|ape|chimpanzee|bear|cat|tiger|lion|wolf|dog|horse|duck|chicken|bird|crab|
spider|snake|lizard|frog|kangaroo|rabbit|elephant|dinosaur|drill sergeant|general|officer|cadet|recruit|bodybuilder|
sumo wrestler|samurai|gladiator|barbarian|viking|peasant|noble|prince|princess|jester|bard|blacksmith|miner|
lumberjack|fisherman|shepherd|merchant|scholar|student|teacher|tourist|shopper|commuter|businessman|supermodel|cheerleader|
bride|groom|mourner|bully|hero|villain|superhero|old lady|elderly man|elderly woman|pregnant woman|
tired worker|exhausted traveler|lost child|sneaky thief|proud king|angry man|happy child|sad clown|scared girl|
martial artist|kung fu master|fencer|swordsman|spearman|human|lady|gentleman|girl|boy|senior citizen|pensioner|
cat burglar|stalker|predator|creature|beast|caveman|drunk woman|tightrope walker|marching band leader|
runway model|catwalk model|diva|ballerina|figure skater|dancer on stage|sleepy person|injured soldier|wounded man""".replace("\n", "").split("|")

ADJECTIVES = """old elderly young tired drunk angry happy sad scared confident injured strong muscular heavy tall short
sneaky proud graceful clumsy nervous exhausted feminine masculine sick weak frail ancient aged senior little small big
large huge fat thin skinny slim overweight obese stocky lanky athletic fit energetic lazy sleepy drowsy weary fatigued
wounded hurt limping crippled lame disabled blind dizzy intoxicated tipsy furious enraged irritated annoyed cheerful
joyful excited jolly gloomy depressed miserable sorrowful frightened terrified afraid fearful anxious worried timid shy
bold brave fearless arrogant cocky smug humble elegant stylish fancy sassy flirty seductive sexy cute pretty handsome
ugly awkward stiff rigid robotic mechanical relaxed calm casual careless carefree cautious careful wary alert vigilant
stealthy quiet silent loud noisy heavy-footed light-footed nimble agile quick fast slow sluggish hurried rushed
impatient patient bored curious confused lost determined focused aggressive hostile menacing threatening gentle kind
friendly polite rude wild crazy mad insane goofy silly playful serious stern solemn dignified regal royal noble majestic
powerful mighty feeble fragile delicate dainty hunched stooped bent crouching crouched kneeling crawling stumbling
staggering swaying wobbly unsteady shaky trembling shivering cold freezing hot sweaty hungry starving thirsty pregnant
barefoot armored armed unarmed burdened encumbered hooded masked cloaked giant tiny normal ordinary average regular
lonely suspicious guilty ashamed embarrassed triumphant victorious defeated heartbroken lovesick dramatic theatrical""".split()

ADVERBS = """slowly quickly fast briskly casually carefully cautiously confidently proudly arrogantly angrily happily sadly
tiredly wearily drunkenly sneakily quietly loudly heavily lightly gracefully elegantly clumsily stiffly nervously timidly
fearfully aggressively calmly lazily energetically excitedly hurriedly steadily menacingly seductively robotically
stealthily bravely majestically bouncily painfully smoothly rigidly intentionally naturally normally rapidly swiftly
speedily hastily leisurely sluggishly gradually gently softly silently noisily furiously joyfully cheerfully gloomily
miserably sorrowfully anxiously hesitantly reluctantly eagerly boldly fearlessly smugly humbly stylishly awkwardly
mechanically relaxedly carelessly warily alertly impatiently patiently curiously determinedly threateningly politely
rudely wildly crazily madly playfully seriously solemnly regally nobly powerfully weakly feebly delicately daintily
unsteadily shakily dizzily sleepily drowsily wobbly frantically desperately triumphantly dramatically theatrically
purposefully aimlessly absentmindedly thoughtfully cautiously suspiciously secretly furtively covertly discreetly
steadfastly firmly loosely tensely fluidly jerkily erratically rhythmically briskly sharply abruptly suddenly
continuously repeatedly constantly briefly momentarily forcefully vigorously violently tenderly lovingly coldly warmly""".split()
_multi = ["quite slowly", "very slowly", "very quickly", "very fast", "really fast", "extremely slowly", "extremely fast",
          "super slowly", "a bit faster", "a little faster", "much faster", "somewhat slowly", "as fast as possible",
          "at a normal pace", "at a slow pace", "at a fast pace", "at a brisk pace", "at a leisurely pace",
          "at a steady pace", "at full speed", "at top speed", "at a crawl", "in slow motion", "in a hurry", "in a rush",
          "without a care", "with confidence", "with purpose", "with caution", "with care", "with pride", "with grace",
          "with elegance", "with difficulty", "with effort", "with ease", "with energy", "with enthusiasm", "with joy",
          "with anger", "with fear", "with sadness", "with determination", "with attitude", "with swagger", "with style"]
ADVERBS = sorted(set(ADVERBS)) + _multi

PHRASES = ["on a catwalk", "down a catwalk", "down the catwalk", "along a catwalk", "as if on a catwalk",
           "like they are on a catwalk", "with a catwalk walk", "with a catwalk strut", "in a catwalk style",
           "catwalk style", "like a catwalk model", "doing a catwalk", "in a catwalk",
           "like a zombie", "like a soldier", "like a fashion model", "like an old man", "like a robot", "like a gorilla",
"with a limp", "with a swagger", "on tiptoes", "with long strides", "with short steps", "with small steps",
"with a wide stance", "with their arms swinging", "with their arms crossed", "with their hands on their hips",
"with their hands in their pockets", "with their arms raised", "with their arms out to the side",
"with their hands behind their back", "while looking around", "while carrying a heavy box", "while hunched over",
"while crouching", "while leaning forward", "while leaning back", "with their knees bent", "with a straight back",
"with their head down", "with their chest out", "while stomping", "while dragging their feet",
"while swaying their hips", "while bouncing", "in high heels", "in pain", "while exhausted", "while relaxed",
"while injured", "while drunk", "while dizzy", "while shivering", "in a hurry", "in a straight line", "in a low crouch",
"with heavy steps", "with light steps", "with quiet steps", "holding their stomach", "holding a sword",
"waving their right hand", "holding their left leg",
# crouch / low
"in a crouch", "in a deep crouch", "crouched low", "crouching low", "bent low", "staying low", "keeping low",
"low to the ground", "close to the ground", "with bent knees", "with their knees deeply bent", "in a squat",
"while squatting", "in a half crouch", "while ducking", "ducking their head", "on all fours", "on their hands and knees",
"on their knees", "on their belly", "while crawling", "hunched down", "stooped over", "bent over", "bent forward",
"bent at the waist", "with a hunched back", "with their back bent", "with a stoop", "doubled over",
# stealth
"with soft steps", "with silent steps", "with careful steps", "with cautious steps", "with slow, quiet steps",
"with quick, quiet steps", "without making a sound", "without a sound", "making no noise", "trying not to be heard",
"trying not to be seen", "like a thief", "like a ninja", "like a burglar", "like a cat", "like a spy", "like an assassin",
"in the shadows", "while hiding", "while sneaking", "on the balls of their feet", "on their toes", "in a sneaky way",
"in a stealthy manner", "as if stalking prey", "as if hunting",
# old / weak / hurt
"like an old woman", "like an elderly person", "like a tired old man", "like a very old person", "with a cane",
"with a walking stick", "leaning on a cane", "using a walker", "on crutches", "with a bad knee", "with a bad back",
"with an injured leg", "with a hurt foot", "with a wounded leg", "favoring their left leg", "favoring their right leg",
"dragging one leg", "dragging their left foot", "dragging their right foot", "with a heavy limp", "with a slight limp",
"clutching their side", "clutching their chest", "holding their back", "holding their head", "holding their knee",
"holding their right arm", "holding their left arm", "while wounded", "while sick", "while tired", "while weak",
"while sleepy", "half asleep", "barely able to stand", "about to collapse", "out of breath", "with shaky legs",
"with trembling legs", "with wobbly legs", "on unsteady feet", "while swaying", "while staggering", "while stumbling",
"while limping", "while shuffling", "as if drunk", "as if exhausted", "as if injured", "as if in pain",
"as if carrying a heavy load", "as if walking on ice", "as if walking through mud", "as if walking through deep snow",
"as if walking against the wind", "as if walking on hot coals", "as if on a tightrope", "as if balancing on a beam",
# elegant / feminine / style
"like a ballet dancer", "like a ballerina", "like a model", "like a supermodel", "like a model on a catwalk",
"like a runway model", "like a dancer", "like a princess", "like a queen", "like a king", "like a lady",
"like a young lady", "like a woman", "like a man", "like a diva", "with swaying hips", "with a sway in their hips",
"with a feminine gait", "with a masculine gait", "with a graceful gait", "with an elegant gait", "with a proud gait",
"with a confident stride", "with a bouncy step", "with a spring in their step", "with a skip in their step",
"with attitude", "with flair", "with poise", "with their nose in the air", "with their head held high",
"with their chin up", "with their shoulders back", "with their shoulders slumped", "with slumped shoulders",
"with drooping shoulders", "with their head hanging", "with their head bowed", "looking at the ground",
"looking down", "looking up", "looking at the sky", "looking left and right", "looking over their shoulder",
"looking behind them", "glancing around", "while looking back", "while scanning the area", "while searching",
# speed / stride
"at a jog", "at a run", "at a sprint", "at a trot", "at a slow walk", "at a fast walk", "with quick steps",
"with fast steps", "with rapid steps", "with hurried steps", "with slow steps", "with big steps", "with large steps",
"with huge steps", "with giant steps", "with tiny steps", "with little steps", "with wide steps", "with narrow steps",
"with long steps", "with short strides", "with quick strides", "with powerful strides", "with high knees",
"lifting their knees high", "raising their knees", "kicking their heels up", "with their feet wide apart",
"with their legs apart", "with their feet close together", "with their legs together", "with crossed steps",
"crossing their feet", "heel to toe", "one foot in front of the other", "with a narrow stance", "bow-legged",
"knock-kneed", "pigeon-toed", "with their toes pointed out", "with their toes pointed in", "flat-footed",
# arms
"with their arms folded", "with folded arms", "with crossed arms", "with their arms up", "with both arms raised",
"with their hands up", "with their hands in the air", "with their hands above their head",
"with their arms above their head", "with their arms out", "with outstretched arms", "with their arms spread wide",
"with their arms stretched out to the sides", "with their arms stretched forward", "with their arms in front of them",
"with their arms at their sides", "with their arms by their sides", "with their arms hanging loosely",
"with their arms hanging limp", "with stiff arms", "without swinging their arms", "swinging their arms",
"swinging their arms widely", "swinging their arms wildly", "pumping their arms", "with their arms behind their back",
"with their hands clasped behind their back", "with their hands clasped in front", "with their hands together",
"with their hands on their head", "with their hands behind their head", "with their hands on their knees",
"with one hand on their hip", "with their left hand on their hip", "with their right hand on their hip",
"with their left arm raised", "with their right arm raised", "with their left hand raised", "with their right hand raised",
"with one arm raised", "with one hand raised", "raising their right hand", "raising their left hand",
"raising both hands", "waving", "waving their left hand", "waving both hands", "waving their arms", "while waving",
"waving hello", "waving goodbye", "pointing forward", "pointing ahead", "pointing with their right hand",
"pointing to the left", "pointing to the right", "pointing up", "clapping their hands", "while clapping",
"snapping their fingers", "with clenched fists", "with their fists raised", "with their fists up", "in a fighting stance",
"with their guard up", "shadow boxing", "while punching", "flapping their arms", "flapping their arms like a bird",
"with their arms like wings", "rubbing their hands", "wringing their hands", "scratching their head",
"covering their face", "covering their eyes", "covering their ears", "shielding their eyes", "wiping their forehead",
"hugging themselves", "with their arms wrapped around themselves", "rubbing their arms", "checking their watch",
"talking on the phone", "holding a phone to their ear", "looking at their phone", "texting on their phone",
# carrying / holding
"while carrying a box", "while carrying a heavy load", "while carrying a heavy bag", "while carrying a heavy object",
"carrying something heavy", "carrying a heavy box", "carrying a box with both hands", "carrying a bucket in each hand",
"carrying a tray", "carrying a baby", "carrying a child", "carrying a backpack", "carrying a heavy backpack",
"carrying a sack over their shoulder", "carrying a log on their shoulder", "carrying a suitcase", "carrying a bag",
"carrying a sword", "carrying a spear", "carrying a shield", "carrying a torch", "carrying a lantern",
"holding a torch", "holding a torch up high", "holding a lantern", "holding a shield", "holding a sword and shield",
"holding a spear", "holding a staff", "holding a bow", "holding a gun", "holding a rifle", "aiming a rifle",
"holding a pistol", "aiming a bow", "holding a cup", "holding a drink", "holding an umbrella", "holding a flag",
"holding a stick", "holding a rope", "holding a heavy hammer", "holding a sword in their right hand",
"holding a sword in both hands", "holding a sword above their head", "with a sword drawn", "with a weapon drawn",
"with their weapon raised", "with their sword raised", "swinging a sword", "while swinging a sword",
"holding something in their right hand", "holding something in their left hand", "holding something with both hands",
"holding their hands out", "holding their arms out for balance", "holding onto a railing", "holding the handrail",
"pushing a cart", "pushing something heavy", "pulling a rope", "pulling something heavy", "dragging a heavy sack",
"dragging something behind them",
# characters
"like a monster", "like a ghost", "like a mummy", "like a skeleton", "like a vampire", "like a werewolf",
"like a penguin", "like a duck", "like a chicken", "like a monkey", "like an ape", "like a chimpanzee", "like a bear",
"like a tiger", "like a lion", "like a wolf", "like a dog", "like a horse", "like a crab", "like a spider",
"like a snake", "like a frog", "like a kangaroo", "like a rabbit", "like an elephant", "like a dinosaur",
"like a giant", "like a dwarf", "like a child", "like a toddler", "like a baby", "like a teenager", "like a drunk",
"like a drunk person", "like a sleepwalker", "like a guard", "like a knight", "like a warrior", "like a samurai",
"like a cowboy", "like a pirate", "like a sailor", "like a boxer", "like a wrestler", "like a bodybuilder",
"like a sumo wrestler", "like a gymnast", "like an athlete", "like a sprinter", "like a marching soldier",
"like a soldier on parade", "like a drill sergeant", "like a general", "like a clown", "like a mime", "like a puppet",
"like a marionette", "like a machine", "like an android", "like a wind-up toy", "like a superhero", "like a villain",
"like a hero", "like a bully", "like a gangster", "like a rapper", "like a rock star", "like a boss",
"like a businessman", "like a tourist", "like a beggar", "like a peasant", "like a noble", "like a monk",
"like a wizard", "like a caveman", "like an astronaut on the moon", "like a tightrope walker", "like a speed walker",
"like they own the place", "like a predator", "like a creature", "like a beast", "like a hunchback",
# gait oddities
"while skipping", "while hopping", "while jumping", "while marching", "while strutting", "while prancing",
"while tiptoeing", "while lunging", "while dancing", "while spinning", "while twirling", "while zigzagging",
"while weaving side to side", "in a zigzag", "in a zigzag pattern", "in a wavy line", "in a curve", "in an arc",
"in a figure eight", "in circles", "in a small circle", "in a large circle", "in a square", "back and forth",
"side to side", "while stamping their feet", "stamping", "stomping their feet", "with stomping steps",
"with stomps", "with a stomp", "with a heavy tread", "with a bounce", "with a hop", "with a skip", "with a shuffle",
"with a waddle", "with a strut", "with a stagger", "with a stumble", "with a lurch", "with a wobble", "with a sway",
"with a march", "with a goose step", "goose-stepping", "high-stepping", "on their heels", "on one leg", "on one foot",
"hopping on one foot", "hopping on their left foot", "hopping on their right foot", "with exaggerated steps",
"with exaggerated movements", "in an exaggerated way", "in a silly way", "in a funny way", "in a strange way",
"in a weird way", "in a goofy way", "in a cartoonish way", "in a dramatic way", "in a robotic way",
"in a mechanical way", "in a stiff way", "with stiff legs", "with straight legs", "without bending their knees",
"with locked knees", "with a stiff back", "with a rigid posture", "with loose limbs", "with a relaxed posture",
"with good posture", "with bad posture", "with poor posture", "with an upright posture", "standing tall",
"tripping over their feet", "tripping", "almost falling", "nearly falling over", "losing their balance",
"struggling to keep their balance", "trying to keep their balance", "while slipping", "while sliding",
# lean
"leaning forward", "leaning forwards", "slightly leaning forward", "slightly leaning forwards", "leaning far forward",
"leaning backward", "leaning backwards", "leaning back", "leaning far back", "leaning to the left",
"leaning to the right", "leaning to one side", "leaning sideways", "tilting to the left", "tilting to the right",
"while leaning to the side", "with a forward lean", "with a backward lean", "with their body tilted forward",
"with their torso leaning forward", "with their upper body bent forward", "with their head forward",
"with their head pushed forward", "with their neck craned forward", "with their head tilted", "with their head up",
"with their head back", "with their chest puffed out", "with a puffed chest", "with their belly out",
"with their hips forward", "with their back arched", "with their back straight", "hunched", "hunched forward",
"hunched over a cane", "while slouching", "slouching", "with a slouch",
# emotion / state
"in anger", "in fear", "in sadness", "in joy", "in a good mood", "in a bad mood", "in a rage", "in a panic",
"in terror", "in despair", "in triumph", "in celebration", "in a daze", "in a trance", "in shock", "in a huff",
"while angry", "while happy", "while sad", "while scared", "while afraid", "while nervous", "while excited",
"while bored", "while confused", "while crying", "while laughing", "while sobbing", "while sulking", "while pouting",
"while panicking", "while trembling", "while shaking", "while shaking with fear", "while shivering from the cold",
"while freezing", "while sweating", "while yawning", "while sneezing", "while coughing", "while daydreaming",
"while thinking", "while lost in thought", "while distracted", "while relaxed and calm", "while tense",
"while on high alert", "while alert", "while wary", "while cautious", "while being careful", "while confident",
"while proud", "while showing off", "feeling confident", "feeling tired", "feeling sick", "feeling dizzy",
"feeling happy", "feeling sad", "feeling scared", "feeling proud", "feeling cold",
# setting (expected neutral)
"in the rain", "at night", "in a forest", "through a castle", "wearing a red hat", "in the dark", "in the snow",
"on the beach", "on a road", "down the street", "through a door", "across the room", "across a field",
"through a crowd", "through tall grass", "through water", "through shallow water", "on ice", "on a narrow ledge",
"on a narrow beam", "on a balance beam", "along a wall", "along a path", "up a hill", "down a hill", "uphill",
"downhill", "up a steep slope", "down a steep slope", "over rough ground", "over rocks", "on uneven ground",
"through a narrow gap", "under a low ceiling", "under a low branch", "into the wind", "against a strong wind",
"wearing heavy armor", "wearing armor", "wearing a heavy backpack", "wearing a long dress", "wearing a dress",
"wearing high heels", "wearing heavy boots", "wearing a cloak", "wearing a hood", "barefoot", "in heavy boots",
"in heels", "in armor", "in heavy armor", "in a long robe", "in the morning", "today", "outside", "indoors",
"for a few steps", "for a while", "for a long time", "a few steps", "two steps", "three steps", "several steps",
"a short distance", "a long way"]

# verb: (3rd person, gerund).  Locomotion first.
def _forms(v: str) -> tuple[str, str]:
    irregular = {"go": ("goes", "going"), "run": ("runs", "running"), "jog": ("jogs", "jogging"),
                 "skip": ("skips", "skipping"), "hop": ("hops", "hopping"), "step": ("steps", "stepping"),
                 "plod": ("plods", "plodding"), "strut": ("struts", "strutting"), "stomp": ("stomps", "stomping"),
                 "trot": ("trots", "trotting"), "pad": ("pads", "padding"), "scurry": ("scurries", "scurrying"),
                 "hurry": ("hurries", "hurrying"), "tiptoe": ("tiptoes", "tiptoeing"), "trek": ("treks", "trekking"),
                 "spin": ("spins", "spinning"), "sit": ("sits", "sitting"), "nod": ("nods", "nodding"),
                 "clap": ("claps", "clapping"), "shrug": ("shrugs", "shrugging"), "tap": ("taps", "tapping"),
                 "slip": ("slips", "slipping"), "trip": ("trips", "tripping"), "stop": ("stops", "stopping"),
                 "lie": ("lies", "lying"), "tie": ("ties", "tying"), "hobble": ("hobbles", "hobbling"),
                 "jab": ("jabs", "jabbing"), "grab": ("grabs", "grabbing"), "stab": ("stabs", "stabbing"),
                 "swim": ("swims", "swimming"), "dig": ("digs", "digging"), "hug": ("hugs", "hugging"),
                 "flap": ("flaps", "flapping"), "scrub": ("scrubs", "scrubbing"), "chop": ("chops", "chopping"),
                 "mop": ("mops", "mopping"), "pat": ("pats", "patting"), "hit": ("hits", "hitting"),
                 "get": ("gets", "getting"), "put": ("puts", "putting"), "bob": ("bobs", "bobbing"),
                 "limp": ("limps", "limping"), "jump": ("jumps", "jumping"), "stamp": ("stamps", "stamping"),
                 "creep": ("creeps", "creeping"), "sweep": ("sweeps", "sweeping"), "leap": ("leaps", "leaping"),
                 "kneel": ("kneels", "kneeling"), "crawl": ("crawls", "crawling"), "prowl": ("prowls", "prowling"),
                 "stroll": ("strolls", "strolling"), "roll": ("rolls", "rolling"), "pull": ("pulls", "pulling"),
                 "wander": ("wanders", "wandering"), "lumber": ("lumbers", "lumbering"),
                 "stagger": ("staggers", "staggering"), "swagger": ("swaggers", "swaggering"),
                 "saunter": ("saunters", "sauntering"), "totter": ("totters", "tottering"),
                 "teeter": ("teeters", "teetering"), "scamper": ("scampers", "scampering"),
                 "canter": ("canters", "cantering"), "meander": ("meanders", "meandering"),
                 "travel": ("travels", "traveling"), "shiver": ("shivers", "shivering"), "cower": ("cowers", "cowering")}
    if v in irregular:
        return irregular[v]
    if re.search(r"(s|sh|ch|x|z)$", v):
        s = v + "es"
    elif re.search(r"[^aeiou]y$", v):
        s = v[:-1] + "ies"
    else:
        s = v + "s"
    if v.endswith("ie"):
        g = v[:-2] + "ying"
    elif v.endswith("e") and not v.endswith("ee"):
        g = v[:-1] + "ing"
    else:
        g = v + "ing"
    return s, g

LOCO = """walk walk walk walk walk walk run run jog sprint dash stroll stride march strut saunter amble trudge plod stomp
shuffle tiptoe creep sneak prowl limp hobble stagger stumble swagger skip hop pace wander lumber waddle crawl lunge dance
move step go travel hurry rush race bolt charge scurry scamper scuttle dart trot gallop bound leap prance sashay glide
slink skulk stalk lurk pad totter teeter lurch sway wobble stamp tramp hike trek roam meander shamble slouch stumble
advance proceed head stride mosey trundle hasten zoom jump hustle parade power-walk speed-walk goose-step sidestep
tread waltz tumble slide skate storm sprint catwalk""".split()
LOCO_PHRASAL = ["power walks", "speed walks", "side steps", "takes a step", "takes a few steps", "takes small steps",
                "takes long strides", "takes slow steps", "takes quick steps", "takes careful steps", "makes their way",
                "is on the move", "keeps walking", "keeps running", "starts walking", "starts running", "begins to walk",
                "begins to run", "continues walking", "goes for a walk", "goes for a run", "breaks into a run",
                "breaks into a jog", "slows down and walks", "speeds up and runs", "does a catwalk", "does a catwalk walk",
                "walks the catwalk", "walks down the catwalk", "struts down the catwalk", "does a model catwalk",
                "walks down a catwalk", "performs a catwalk"]

DIRECTIONS = ["forward"] * 10 + ["forwards"] * 3 + ["", "", "", "", "ahead", "straight ahead", "straight", "backward",
              "backward", "backwards", "backwards", "back", "to the left", "to the right", "left", "right",
              "to their left", "to their right", "sideways", "sideways to the left", "sideways to the right",
              "sideways to their left", "sideways to their right", "sideways to their left while facing forward",
              "sideways to their right while facing forward", "diagonally", "diagonally to the left",
              "diagonally to the right", "forward and to the left", "forward and to the right", "in a circle",
              "in a circle", "around in a circle", "clockwise in a circle", "counterclockwise in a circle",
              "in place", "on the spot", "around", "away", "in a straight line", "in an S shape", "in a zigzag",
              "up a flight of stairs", "down a flight of stairs", "up the stairs", "down the stairs", "upstairs",
              "downstairs", "up some steps", "down some steps", "up a ramp", "down a ramp", "up a ladder",
              "forward and then stops", "forward and stops", "forward then turns around", "forward and turns left",
              "forward and turns right", "forward, turns around and walks back", "forward and then backward",
              "back and forth", "from side to side", "toward the camera", "away from the camera", "a few steps forward",
              "two steps forward", "one step forward", "a few steps back", "one step back", "one step to the left",
              "one step to the right"]

ACTIONS = """stands still|stands|is standing|stands in place|stands up|stands up straight|stands upright|stands tall|
stands comfortably|stands idle|stands and waits|stands with their arms crossed|stands with their hands on their hips|
stands on one leg|stands on their toes|stands at attention|stands guard|stands relaxed|stands and looks around|
stands and breathes heavily|stands and shifts their weight|shifts their weight from foot to foot|waits|waits patiently|
waits impatiently|idles|does nothing|stays still|remains still|doesn't move|comes to a stop|stops|stops walking|
stops and stands still|stops and looks around|comes to a natural stop and stands comfortably|slows to a stop|halts|
freezes|pauses|jumps|jumps up|jumps up and down|jumps forward|jumps backward|jumps backwards|jumps to the left|
jumps to the right|jumps in place|jumps high|jumps over an obstacle|jumps over something|jumps on one leg|hops in place|
hops on one foot|hops forward on one leg|leaps forward|leaps into the air|does a jumping jack|does jumping jacks|
sits down|sits down on a chair|sits on the ground|sits on the floor|sits cross-legged|sits and then stands up|
sits down and stands up again|gets up from a chair|gets up|gets up from the ground|gets up off the floor|
kneels|kneels down|kneels on one knee|drops to one knee|drops to their knees|gets on their knees|crouches|crouches down|
crouches low|crouches low and still with their knees bent|crouches and looks around|crouches behind cover|squats|
squats down|does a squat|does squats|ducks|ducks down|ducks under something|lies down|lies down on the ground|
lies on the floor|lies on their back|lies on their stomach|lies down and gets back up|falls|falls down|falls over|
falls to the ground|falls forward|falls backward|falls on their back|trips and falls|collapses|collapses to the ground|
faints|rolls on the ground|rolls forward|does a forward roll|does a somersault|does a cartwheel|does a backflip|
does a handstand|does a push-up|does push-ups|does a sit-up|does lunges|does a lunge|stretches|stretches their arms|
stretches their legs|stretches their back|warms up|bends down|bends over|bends forward|bends down to pick something up|
picks something up|picks something up from the ground|picks up a box|picks up a heavy box|lifts a heavy box|
lifts something heavy|lifts something above their head|puts something down|puts a box down|places something on a table|
throws something|throws a ball|throws a ball with their right hand|throws a punch|catches a ball|catches something|
kicks|kicks with their right leg|kicks with their left leg|is kicking with their right leg|kicks a ball|
kicks something|does a high kick|does a roundhouse kick|punches|punches with their left hand|punches with their right hand|
punches the air|throws punches|boxes|shadow boxes|jabs with their left hand|fights|blocks|blocks a punch|dodges|
dodges to the left|dodges to the right|swings a sword|swings a sword with their right hand|slashes with a sword|
stabs with a sword|draws a sword|swings a bat|swings an axe|chops wood|shoots a bow|draws a bow|aims a gun|
waves|waves with their right hand|waves with their left hand|waves with both hands|waves hello|waves goodbye|
raises their right hand|raises their left hand|raises both arms|raises their arms above their head|lowers their arms|
puts their hands up|puts their hands on their hips|crosses their arms|folds their arms|claps|claps their hands|
points forward|points to the left|points to the right|points at something|salutes|bows|bows down|
bows down and then stands upright|bows deeply|takes a bow|curtsies|nods|nods their head|shakes their head|
looks around|looks left and right|looks over their shoulder|looks up|looks down|looks behind them|turns their head|
turns around|turns left|turns right|turns to the left|turns to the right|turns 180 degrees|turns 90 degrees to the left|
turns 90 degrees to the right|turns in place|turns on the spot|turns around in place|turns around and walks away|
turns in place with small balanced steps|spins|spins around|spins in place|twirls|pivots|pivots on one foot|
dances|dances happily|dances in place|dances a waltz|dances salsa|dances ballet|does a ballet spin|does a pirouette|
dances hip hop|does a little dance|does a victory dance|sways to music|sways side to side|sways back and forth|
rocks back and forth|bounces on their toes|bounces in place|celebrates|cheers|cheers with both arms raised|
pumps their fist|shrugs|shrugs their shoulders|scratches their head|wipes their forehead|rubs their eyes|yawns|
yawns and stretches|coughs|sneezes|laughs|cries|shivers|trembles|shakes with fear|cowers|flinches|recoils|
steps back in fear|backs away|backs away slowly|backs up|retreats|side steps to the right|side steps to the left|
steps to the side|steps aside|steps over an obstacle|steps over something|steps up onto a platform|steps down|
climbs|climbs a ladder|climbs up|climbs over a wall|climbs stairs|climbs up a flight of stairs|descends stairs|
goes up the stairs|goes down the stairs|balances on one leg|balances on a beam|walks on a tightrope|swims|
pushes something|pushes a heavy object|pulls something|pulls a rope|opens a door|closes a door|knocks on a door|
drinks from a cup|drinks|eats|talks on the phone|checks their watch|ties their shoes|puts on a hat|plays the guitar|
plays the violin|plays the drums|plays golf|swings a golf club|swings a tennis racket|shoots a basketball|
dribbles a basketball|sweeps the floor|mops the floor|digs with a shovel|hammers a nail|marches in place|jogs in place|
runs in place|walks in place|runs and jumps|runs and then stops|walks and falls to the ground|walks and then sits down|
walks forward and picks something up|walks forward and waves|walks forward and bows|walks up to something and kicks it|
runs forward and jumps|walks a few steps and stops|walks forward and looks around|walks and then starts running|
runs and then slows to a walk|sneaks forward and stops to look around|crawls on the floor|crawls forward|
crawls on their hands and knees|crawls on their belly|crawls backward""".replace("\n", "").split("|")

POSTURE_PREFIX = ["in a low crouch", "crouched low", "crouching", "in a crouch", "on tiptoes", "hunched over",
                  "with their knees bent", "with their arms crossed", "with their arms raised", "holding a sword",
                  "carrying a heavy box", "leaning forward", "bent over", "with a limp", "in heavy armor", "in pain",
                  "on all fours", "with their hands on their hips", "standing tall", "with a cane"]

BARE = ["walk forward", "walking", "walk", "run", "running", "walk backward", "run forward", "sneak", "sneaking",
        "crouch", "crouching", "jump", "jumping", "dance", "dancing", "stand", "standing", "idle", "turn left",
        "turn right", "turn around", "jog", "jogging", "sprint", "crawl", "crawling", "sit", "sitting", "wave", "kick",
        "punch", "limp", "limping", "march", "marching", "tiptoe", "stagger", "zombie walk", "old man walk",
        "sneaky walk", "drunk walk", "happy walk", "sad walk", "angry walk", "tired walk", "proud walk", "catwalk", "catwalk walk", "catwalking", "catwalk strut", "catwalk forward", "model catwalk",
        "model walk", "slow walk", "fast walk", "normal walk", "casual walk", "elegant walk", "feminine walk",
        "masculine walk", "injured walk", "crouch walk", "robot walk", "soldier march", "walk in a circle"]


# Words found by tools/distill/sweep.py to matter and to be missing: who a game character is, what they
# carry and where, and bodies the teacher acts on that were only ever dictionary words.
GAME_ROLES = """warrior mage wizard guard bandit hunter thief assassin archer knight barbarian orc elf dwarf khajiit argonian
nord dragon skeleton draugr vampire werewolf giant troll peasant beggar noble priest monk blacksmith innkeeper bard jarl
farmer merchant sailor pirate prisoner executioner necromancer paladin ranger rogue cleric druid sorcerer witch ghost
goblin ogre demon gladiator samurai viking mercenary scout spy courier pilgrim hermit miner lumberjack fisherman
servant maid housecarl companion stormcloak legionnaire""".split() + [
    "imperial soldier", "city guard", "court wizard", "tavern wench", "stormcloak soldier"]
DOES = ["walks forward", "runs forward", "sneaks forward", "stands still", "walks backward", "sprints forward",
        "side steps to the left", "jogs forward", "walks forward slowly", "turns around"]
GAME_PHRASES = """holding a sword and shield|with a sword and shield raised|with a bow drawn|with a weapon drawn|with their weapon drawn|
with a two-handed sword|with a greatsword over their shoulder|holding a torch|holding a torch up high|holding a staff|
leaning on a staff|carrying a heavy load|carrying a heavy pack|carrying a body over their shoulder|wearing heavy armor|
in heavy plate armor|in light armor|in robes|in a long dress|in high heels|barefoot|over-encumbered|encumbered|wounded|
badly wounded|bleeding|exhausted|out of breath|freezing|shivering in the cold|through deep snow|in knee-deep water|
through mud|uphill|downhill|on ice|on a narrow ledge|in the dark|in a blizzard|against a strong wind|drunk on mead|
casting a spell|with both hands raised to cast a spell|with glowing hands|ready to fight|in a combat stance|
in a fighting stance|with their guard up|on patrol|on guard duty|with their sword at the ready|with their shield up|
with a dagger in hand|with daggers drawn|aiming a bow|with an arrow nocked|keeping to the shadows|hiding from guards|
trying not to be seen|without making a sound|looking over their shoulder|looking around nervously|looking for a fight|
with their chest puffed out|with their chin up|with a swagger|with a hunch|with a stoop|with bowed legs|with stiff legs|
dragging one leg|favoring their left leg|favoring their right leg|clutching their stomach|clutching their arm|
holding their side|holding their head|with one hand on their sword hilt|with their hand on their hip|
with their thumbs in their belt|with their arms swinging|with their arms stiff at their sides|with their arms folded|
with clenched fists|with their fists raised|with their hands in the air|with their hands tied behind their back|
in chains|in shackles|like a predator|like a cat|like a wolf|like a bear|like a snake|like a bird|like a drunk|
like a nobleman|like a noblewoman|like a beggar|like a brute|like a bully|like a coward|like a hero|like a villain|
like a king surveying his land|like a guard on patrol|like a hunter stalking prey|like a thief in the night|
like a dancer|like a courtesan|like a tavern wench|like a lady of the court|with feminine grace|with masculine swagger|
with a manly stride|with a womanly sway|with swaying hips|with a sultry walk|with dainty steps|with heavy footsteps|
with thundering steps|with long strides|with a spring in their step|with a bounce|with purpose|with authority|
with menace|with dignity|with pride|with shame|in fear|in terror|in a rage|in grief|in despair|in triumph|
after a long battle|after a long journey|before a battle|at a funeral|at a wedding|in a tavern|in a dungeon|
as if stalking prey|as if being followed|as if walking on hot coals|as if on a tightrope|as if carrying the world|
as if nothing happened|as if very cold|as if very hot|as if drunk|as if half asleep|as if in a trance|
half crouched|crouched behind a shield|in a deep crouch|bent double|low to the ground|close to the walls|
at a crouch with a bow drawn|at a crouch with a dagger|in a low stance with a weapon ready""".replace("\n", "").split("|")
ANIMALS = """newt lizard pheasant spider crab snake cat wolf bear bird chicken duck penguin monkey ape frog horse dog deer
rabbit mouse rat elephant giraffe ostrich flamingo crocodile turtle snail kangaroo lion tiger fox bull goat pig cow owl
eagle bat ant beetle scorpion dinosaur gorilla chimpanzee sloth panther lemur squirrel seal""".split()
BODY_PHRASES = ["prone", "while prone", "lying prone", "in a prone position", "supine", "face down", "face up",
                "flat on the ground", "flat on their stomach", "flat on their back", "on their stomach", "on their back",
                "belly to the ground", "in a vogue pose", "voguing", "while parrying", "parrying", "while blocking"]
ROLES += [r for r in GAME_ROLES if r not in ROLES]
PHRASES += [p for p in GAME_PHRASES + BODY_PHRASES + [f"like {'an' if a[0] in 'aeiou' else 'a'} {a}" for a in ANIMALS] if p not in PHRASES]


def labels(adjectives, adverbs, phrases, roles, loco):
    """The words as labels rather than sentences: "thief walk", "sprinting", "walk quietly"."""
    out = []
    for r in roles:
        an = "an" if r[0] in "aeiou" else "a"
        out += [f"{r} walk", f"{r} walking", f"walk like {an} {r}", f"walking like {an} {r}", f"{r} run", f"{r} idle", r,
                f"{an} {r} walking", f"{r} sneak", f"{r} walk forward"]
    for a in ANIMALS:
        out += [f"{a} walk", f"{a} walking", f"walk like {'an' if a[0] in 'aeiou' else 'a'} {a}", f"{a} crawl", f"{a} run"]
    for a in adjectives:
        out += [f"{a} walk", f"{a} walking", f"{a} run", f"{a} idle", f"{a} person walking", a, f"{a} stand", f"{a} walk forward"]
    for v in sorted(set(loco)):
        s, g = _forms(v)
        out += [v, g, f"{v} forward", f"{g} forward", f"{v} walk", f"{g} walk", f"{v} backward", f"{g} in place", f"{g} left",
                f"slow {v}", f"fast {v}"]
    for a in adverbs:
        out += [f"walk {a}", f"walking {a}", f"run {a}", a, f"stand {a}", f"sneak {a}", f"walk forward {a}"]
    for p in phrases:
        out += [p, f"walk {p}", f"walking {p}", f"run {p}", f"standing {p}", f"sneak {p}", f"walk forward {p}"]
    return list(dict.fromkeys(out))


def art(word: str) -> str:
    return "An" if word[0].lower() in "aeiou" else "A"


class Gen:
    def __init__(self, rng: random.Random, adjectives, adverbs, phrases, roles, loco, dictwords, dict_share=0.195):
        self.r = rng
        self.dict_share = dict_share
        self.adj, self.adv, self.phr, self.roles, self.loco, self.dict = adjectives, adverbs, phrases, roles, loco, dictwords

    def subject(self) -> str:
        r = self.r.random()
        if r < 0.70:
            return self.r.choice(SUBJECTS)
        if r < 0.85 and self.adj:
            a = self.r.choice(self.adj)
            return f"{art(a)} {a} {self.r.choice(['person'] * 5 + ['man', 'woman', 'figure', 'character'])}"
        if self.roles:
            role = self.r.choice(self.roles)
            return f"{art(role)} {role}"
        return "A person"

    def verb(self, gerund=False) -> str:
        v = self.r.choice(self.loco)
        return _forms(v)[1] if gerund else _forms(v)[0]

    def mod(self) -> str:
        r = self.r.random()
        if r < 0.38 and self.adv:
            return self.r.choice(self.adv)
        return self.r.choice(self.phr) if self.phr else self.r.choice(self.adv)

    def loco_sentence(self) -> str:
        r, c = self.r.random(), self.r.choice
        d = c(DIRECTIONS)
        sp = lambda *parts: " ".join(p for p in parts if p)
        if r < 0.10:
            return sp(self.subject(), self.verb(), d) + "."
        if r < 0.45:
            return sp(self.subject(), self.verb(), d, self.mod()) + "."
        if r < 0.58:
            j = c([" ", " ", ", ", " and ", " while "]) if True else " "
            m1, m2 = self.mod(), self.mod()
            if j == " while " and not m2.startswith(("holding", "carrying", "waving", "leaning", "looking")):
                j = " "
            return sp(self.subject(), self.verb(), d, m1 + j + m2) + "."
        if r < 0.66 and self.adv:
            a = c(self.adv)
            return sp(self.subject(), a, self.verb(), d) + "."
        if r < 0.76:
            return sp(self.subject(), "is", self.verb(True), d, self.mod() if self.r.random() < 0.7 else "") + "."
        if r < 0.82:
            return sp(self.subject(), c(POSTURE_PREFIX) if self.r.random() < 0.5 else self.mod(), self.verb(), d,
                      self.mod() if self.r.random() < 0.5 else "") + "."
        if r < 0.87:
            return sp(self.subject(), c(LOCO_PHRASAL), d, self.mod() if self.r.random() < 0.6 else "") + "."
        if r < 0.93:
            return sp(self.subject(), self.verb(), d, self.mod()) + c([", then ", " and then ", " and "]) + c(ACTIONS) + "."
        if r < 0.97:
            v2 = self.verb()
            return sp(self.subject(), self.verb(), d) + c([" and then ", ", then ", " and "]) + sp(v2, c(DIRECTIONS), self.mod() if self.r.random() < 0.5 else "") + "."
        m = self.mod()
        return sp(m[0].upper() + m[1:] + ",", self.subject().lower() if self.r.random() < 0.9 else self.subject(), self.verb(), d) + "."

    def action_sentence(self) -> str:
        a = self.r.choice(ACTIONS)
        r = self.r.random()
        if r < 0.45:
            return f"{self.subject()} {a}."
        if r < 0.85:
            return f"{self.subject()} {a} {self.mod()}."
        return f"{self.subject()} {a} and then {self.r.choice(ACTIONS)}."

    def dict_sentence(self) -> str:
        """A word the encoder was never built around, in a slot where a style word would go."""
        w, c, r = self.r.choice(self.dict), self.r.choice, self.r.random()
        v = _forms(c(["walk"] * 6 + ["run", "jog", "sneak", "move", "step", "march"]))[0]
        d = c(["forward"] * 6 + ["", "forwards", "backward", "to the left", "in a circle", "ahead"])
        sp = lambda *parts: " ".join(p for p in parts if p)
        if r < 0.30:
            return sp("A person", v, d, w) + "."
        if r < 0.45:
            return sp(art(w), w, "person", v, d) + "."
        if r < 0.58:
            return sp(art(w), w, v, d) + "."
        if r < 0.70:
            return sp("A person", v, d, c(["like a", "with a", "in a", "while", "with", "in", "on", "like", "as if", "holding a", "and", "through the", "at the"]), w) + "."
        if r < 0.80:
            return sp("A person", w + ("" if w.endswith("s") else "s"), d) + "."
        if r < 0.88:
            return sp("A person", w, v, d) + "."
        if r < 0.94:
            return sp("A person", v, d, w, c(self.dict)) + "."
        return sp(c(self.dict).capitalize(), w, c(self.dict)) + "."

    def surface(self, s: str) -> str:
        r = self.r.random()
        if r < 0.03:
            return s.rstrip(".")
        if r < 0.05:
            return s.lower()
        if r < 0.06:
            return s.lower().rstrip(".")
        if r < 0.065:
            return s.upper()
        if r < 0.075:
            return s.replace("A person ", "", 1) if s.startswith("A person ") else s
        return s

    def sentence(self) -> str:
        r = self.r.random()
        rest = 1.0 - self.dict_share - 0.005
        if r < rest * 0.775:
            s = self.loco_sentence()
        elif r < rest:
            s = self.action_sentence()
        elif r < 0.995 and self.dict:
            s = self.dict_sentence()
        else:
            s = self.r.choice(BARE)
        return re.sub(r"\s+", " ", self.surface(s)).strip()


def systematic(adjectives, adverbs, phrases, roles, loco):
    """Every style word at least once in the plainest frames."""
    out = []
    for base_v, d in (("walks", "forward"), ("walks", ""), ("runs", "forward"), ("walks", "backward"), ("is walking", "forward"),
                      ("moves", "forward"), ("jogs", "forward"), ("stands", ""), ("walks", "forwards"), ("walks", "to the left")):
        vd = f"{base_v} {d}".strip()
        for a in adverbs:
            out.append(f"A person {vd} {a}.")
        for p in phrases:
            out.append(f"A person {vd} {p}.")
        for a in adjectives:
            out.append(f"{art(a)} {a} person {vd}.")
        for role in roles:
            out.append(f"{art(role)} {role} {vd}.")
    for v in sorted(set(loco)):
        s, g = _forms(v)
        for d in ("forward", "", "backward", "forwards", "to the left", "to the right", "in a circle", "ahead", "slowly", "quickly"):
            out.append(f"A person {s} {d}".strip() + ".")
            out.append(f"A person is {g} {d}".strip() + ".")
    for a in ACTIONS:
        out += [f"A person {a}.", f"The person {a}.", f"A man {a}.", f"A woman {a}.", f"Someone {a}."]
    out += BARE
    return out


def more(a) -> int:
    """More of the same for training, keeping what was held out held out."""
    held = json.loads((a.out / "heldout_words.json").read_text())
    words = [w for w in a.dict.read_text().split() if re.fullmatch(r"[a-z]{3,13}", w)]
    random.Random(7).shuffle(words)  # as main() did, whose first 1500 are the held-out dictionary words
    words = words[1500:]
    keep = lambda lst, out: [w for w in lst if w not in set(out)]
    g = Gen(random.Random(a.seed), keep(sorted(set(ADJECTIVES)), held["adjectives"]), keep(sorted(set(ADVERBS)), held["adverbs"]),
            keep(sorted(set(PHRASES)), held["phrases"]), keep(sorted(set(ROLES)), held["roles"]), keep(LOCO, held["verbs"]),
            words, a.dict_share)
    seen = set()
    for f in a.out.glob("*.txt"):
        seen.update(ln.strip() for ln in f.read_text().splitlines())
    new = dict()
    must = a.must.lower() if a.must else ""
    while len(new) < a.n:
        s = g.sentence()
        if s not in seen and must in s.lower():
            new.setdefault(s)
    (a.out / f"{a.more}.txt").write_text("\n".join(new) + "\n")
    print(len(new), "more training sentences in", a.out / f"{a.more}.txt")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--probes", type=Path)
    ap.add_argument("--n", type=int, default=260000)
    ap.add_argument("--dict", type=Path, default=Path("/usr/share/dict/american-english"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--more", help="write only <more>.txt: --n further training sentences from --seed, with the "
                    "held-out words and sentences already in the directory left out")
    ap.add_argument("--must", help="with --more: only sentences that have this word in them (to teach one word)")
    ap.add_argument("--dict-share", type=float, default=0.195, help="share of sentences built around a dictionary word")
    a = ap.parse_args()
    if a.more:
        return more(a)
    rng = random.Random(a.seed)

    probes = set()
    if a.probes and a.probes.exists():
        probes = {ln.strip() for ln in a.probes.read_text().splitlines() if ln.strip()}

    words = [w for w in a.dict.read_text().split() if re.fullmatch(r"[a-z]{3,13}", w)] if a.dict.exists() else []
    rng.shuffle(words)
    held_dict, words = words[:1500], words[1500:]

    # Words kept out of training altogether, to see what the student does with vocabulary it never met.
    # Words the probe set is built on stay in training; the probe *sentences* do not.
    probe_text = " ".join(probes).lower()
    def split(lst, frac):
        lst = sorted(set(lst))
        cand = [w for w in lst if w.lower() not in probe_text]
        k = set(rng.sample(cand, int(len(lst) * frac)))
        return [w for w in lst if w not in k], sorted(k)
    adj, h_adj = split(ADJECTIVES, 0.08)
    adv, h_adv = split(ADVERBS, 0.08)
    phr, h_phr = split(PHRASES, 0.08)
    roles, h_roles = split(ROLES, 0.08)
    loco_u, h_loco = split(LOCO, 0.08)
    loco = [v for v in LOCO if v in set(loco_u)]

    g = Gen(rng, adj, adv, phr, roles, loco, words)
    train = dict.fromkeys(systematic(adj, adv, phr, roles, loco))
    # the plugin's own kinds of sentence
    train.update(dict.fromkeys([
        "A person comes to a natural stop and stands comfortably, breathing softly and subtly shifting their weight.",
        "A person turns in place with small balanced steps, shifting weight between their feet, then stands comfortably.",
        "A person walks forwards slightly leaning forwards.", "A person walks backward carefully.",
        "A person steps sideways to their left while facing forward.", "A person steps sideways to their right while facing forward.",
        "A person walks up a flight of stairs.", "A person walks down a flight of stairs.", "A person jogs forward.",
        "A person moves backward quickly.", "A person shuffles quickly sideways to their left while facing forward.",
        "A person shuffles quickly sideways to their right while facing forward.",
        "A person crouches low and still with their knees bent, watching ahead.",
        "A person crouched low turns on the spot with quiet steps.", "A person sneaks forward in a low crouch with quiet steps.",
        "A person in a low crouch creeps backward with quiet steps.",
        "A person in a low crouch creeps sideways to their left with quiet steps.",
        "A person in a low crouch creeps sideways to their right with quiet steps.",
        "A person hurries forward in a low crouch with quick, quiet steps."]))
    while len(train) < a.n:
        train.setdefault(g.sentence())
    held_sent = dict()
    while len(held_sent) < 3000:
        s = g.sentence()
        if s not in train and s not in probes:
            held_sent.setdefault(s)
    for p in probes:
        train.pop(p, None)

    hg = Gen(rng, h_adj, h_adv, h_phr, h_roles, h_loco or loco, held_dict)
    held_words = dict.fromkeys(s for s in systematic(h_adj, h_adv, h_phr, h_roles, h_loco)
                               if not any(s == f"A person {x}." or s.startswith("The person") or s.startswith("A man ")
                                          or s.startswith("A woman ") or s.startswith("Someone ") for x in ACTIONS)
                               and s not in BARE)
    hw = [s for s in held_words if s not in train and s not in probes]
    rng.shuffle(hw)
    hw = hw[:2500]
    hd = dict()
    while len(hd) < 1000:
        hg.r = rng
        s = hg.dict_sentence()
        if s not in train:
            hd.setdefault(s)

    a.out.mkdir(parents=True, exist_ok=True)
    tr = list(train)
    rng.shuffle(tr)
    (a.out / "train.txt").write_text("\n".join(tr) + "\n")
    (a.out / "heldout_sentences.txt").write_text("\n".join(held_sent) + "\n")
    (a.out / "heldout_words.txt").write_text("\n".join(hw) + "\n")
    (a.out / "heldout_dict.txt").write_text("\n".join(hd) + "\n")
    (a.out / "heldout_words.json").write_text(json.dumps(
        dict(adjectives=h_adj, adverbs=h_adv, phrases=h_phr, roles=h_roles, verbs=h_loco), indent=1))
    print(len(tr), "train;", len(held_sent), "held-out sentences;", len(hw), "held-out-word sentences;", len(hd), "held-out dictionary")
    print("held-out words:", h_adv[:8], h_phr[:5], h_roles[:5], h_loco, h_adj[:8])
    for s in tr[:40]:
        print("  ", s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
