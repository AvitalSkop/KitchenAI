"""Phrasing banks and text rendering for the synthetic inputs.

Every bank is a list of templates. Templates whose index i satisfies i % 5 == 4 (20%) are
HELD OUT: they are never used for training examples and are used for ~half of the test
examples, so the test set measures generalisation to unseen phrasings (plan item 11).
Each rendered example records the ids of the templates it used ("bank:index").
"""
from __future__ import annotations

import random

HELDOUT_EVERY = 5


class Picker:
    """Chooses templates according to the example's split and records their ids."""

    def __init__(self, rng: random.Random, split: str, p_heldout: float = 0.5):
        self.rng, self.split, self.ids = rng, split, []
        self.use_heldout = split == "test" and rng.random() < p_heldout

    def pick(self, bank_name: str, bank: list):
        idx = list(range(len(bank)))
        train_idx = [i for i in idx if i % HELDOUT_EVERY != HELDOUT_EVERY - 1]
        held_idx = [i for i in idx if i % HELDOUT_EVERY == HELDOUT_EVERY - 1]
        pool = held_idx if (self.use_heldout and held_idx) else train_idx
        i = self.rng.choice(pool)
        self.ids.append(f"{bank_name}:{i}")
        return bank[i]


def is_heldout(template_id: str) -> bool:
    return int(template_id.rsplit(":", 1)[1]) % HELDOUT_EVERY == HELDOUT_EVERY - 1


# --------------------------------------------------------------------------------------
# pantry
# --------------------------------------------------------------------------------------
PANTRY_SENTENCE = ["I have ", "I've got ", "At home I have ", "In my kitchen there's ", "Right now I have ",
                   "My fridge and cupboards have ", "I currently have ", "Here's what I have: ", "We have ",
                   "Leftovers in my fridge: ", "I've got these at home: ", "In the kitchen I found ",
                   "So I have ", "My pantry has ", "Available: "]
PANTRY_HEADER = ["Ingredients:", "My pantry:", "What I have:", "Fridge:", "Inventory:", "In my kitchen:",
                 "Pantry list:", "Here's my list:", "Stuff at home:", "Available ingredients:"]
LIST_STYLE = ["comma", "sentence", "dash", "numbered", "semicolon", "bullet"]
ITEM_UNIT = ["{q} {u} {n}", "{q}{u} {n}", "{q} {u} of {n}", "{n}: {q} {u}", "{n} ({q} {u})", "{n} - {q} {u}",
             "{q} {u} {n}", "{n} {q}{u}", "{q} {u} of {n}", "{n}, {q} {u}"]
ITEM_COUNT = ["{q} {n}", "{n} x{q}", "{n}: {q}", "{q} {n}", "{n} ({q})", "{q} x {n}", "{n} - {q}", "{q} {n}",
              "{n}: {q}", "{n} {q}"]

# --------------------------------------------------------------------------------------
# requests
# --------------------------------------------------------------------------------------
SPECIFIC_REQ = [
    "Can I make {dish}{srv}?", "Is it possible to cook {dish}{srv}?", "I'd like to make {dish}{srv}. Do I have everything?",
    "Do I have what I need for {dish}{srv}?", "Could I prepare {dish}{srv} with this?",
    "Thinking of making {dish}{srv} - will that work?", "Would these be enough for {dish}{srv}?",
    "Can you check if I can make {dish}{srv}?", "I'm craving {dish}. Can I make it{srv}?",
    "Is {dish}{srv} doable with what I have?", "Enough for {dish}{srv}?",
    "Planning {dish}{srv} tonight, am I missing anything?", "Can these ingredients make {dish}{srv}?",
    "Want to cook {dish}{srv}. Possible?", "Help me figure out if I can make {dish}{srv}.",
    "Is there any way I can make {dish}{srv}?", "I want {dish}{srv}, can I make it?",
    "Could I whip up {dish}{srv}?", "Do I have enough to make {dish}{srv}?", "Let me know if {dish}{srv} is possible.",
    "I was hoping to make {dish}{srv}. Can I?", "Can {dish}{srv} be made from this?", "Am I able to make {dish}{srv}?",
    "Quick check: {dish}{srv}?", "Would I be able to cook {dish}{srv}?",
]
OPEN_REQ = [
    "What can I make{srv}?", "What can I cook with this{srv}?", "Any idea what I can prepare{srv}?",
    "Suggest a dish I can make{srv}.", "What should I cook{srv}?", "Give me one recipe I can make{srv}.",
    "What's something I could make{srv} with these?", "Any recipe ideas{srv}?", "I'm hungry, what can I make{srv}?",
    "Recommend something to cook{srv}.", "Is there anything I can make{srv}?", "Help me use up these ingredients{srv}.",
    "What would you cook with this{srv}?", "Can I make anything{srv}?", "Surprise me with a dish{srv}.",
    "What dish can I put together{srv}?", "Ideas for a meal{srv}?", "What could I prepare{srv} from this?",
    "Tell me what I can cook{srv}.", "Find me something to make{srv}.",
]
SRV = [" for {n} people", " for {n}", " ({n} servings)", " for {n} servings", " to feed {n}", " for {n} of us",
       " for {n} persons", " for {n} portions", " for {n} people please", " for a group of {n}"]
SRV_ONE = [" for 1 person", " for one", " (1 serving)", " just for me", " for myself"]

# --------------------------------------------------------------------------------------
# hard constraints written in the message (always HARD)
# --------------------------------------------------------------------------------------
DIET = {
    "vegan": ["It has to be vegan.", "I'm vegan.", "Vegan only, please.", "I don't eat any animal products.",
              "Nothing from animals please, I'm vegan.", "Plant-based only.", "Make it vegan."],
    "vegetarian": ["I'm vegetarian.", "No meat or fish please.", "It must be vegetarian.", "I don't eat meat or fish.",
                   "Keep it meat-free (no fish either).", "Vegetarian dish please.", "No meat, I'm veggie."],
    "gluten-free": ["It must be gluten-free.", "I have celiac disease, so no gluten.", "Gluten-free please.",
                    "I can't have gluten.", "Nothing with wheat or gluten.", "Needs to be GF.", "Avoid gluten completely."],
    "dairy-free": ["No dairy please.", "It must be dairy-free.", "I can't have any dairy.",
                   "I'm lactose intolerant, so no dairy at all.", "Avoid milk products.", "Dairy-free only.",
                   "Nothing with milk, butter or cheese."],
    "nut-free": ["I'm allergic to nuts.", "It must be nut-free.", "No nuts, please (peanuts included).",
                 "Nut allergy here.", "Keep it nut-free.", "No nuts or peanuts.", "Severe nut allergy in the family."],
    "egg-free": ["It must be egg-free.", "No eggs in the dish, please.", "I can't eat eggs.",
                 "Egg allergy, so nothing with eggs.", "Avoid eggs.", "Make it without eggs.", "Eggs are a no-go."],
}
TASTE = {"sweet": ["I'm craving something sweet.", "I want something sweet.", "Something sweet would be nice.",
                   "In the mood for something sugary.", "Something sweet, please."],
         "savory": ["I want something savory.", "Nothing sweet please, something savory.",
                    "Something savory, not a dessert.", "I'm not in the mood for sweets.", "Savory please."]}
MEAL = {"breakfast": ["It's for breakfast.", "I need breakfast.", "Looking for a breakfast idea.",
                      "Something for the morning.", "Breakfast time!"],
        "main": ["It's for dinner.", "I need a main course for lunch.", "It's for dinner tonight.",
                 "I need a proper meal for lunch.", "Main course, please."],
        "dessert": ["I want a dessert.", "It's for dessert.", "Something for after dinner, a dessert.",
                    "Dessert ideas please.", "I need a dessert."],
        "snack": ["Just a snack.", "I want a light snack.", "Something small to snack on.", "Snack time.",
                  "Only a quick snack."]}
TIME = ["I only have {t} minutes.", "It must take no more than {t} minutes.", "Max {t} minutes.",
        "I have at most {t} minutes to cook.", "I need it ready within {t} minutes, start to finish.",
        "No more than {t} minutes in total, please.", "Time limit: {t} min.", "Got {t} minutes tops.",
        "It has to be on the table in {t} minutes.", "Total time at most {t} minutes."]
METHOD = {"no_oven": ["My oven is broken.", "No oven please.", "I don't have an oven.", "No baking in the oven.",
                      "Can't use the oven today."],
          "no_cook": ["I have no stove or oven, so nothing that needs cooking.", "It has to be no-cook.",
                      "I can't use any heat.", "No cooking at all please, I have no kitchen.", "Nothing that needs heating."]}
EXCLUDE = ["I don't eat {x}.", "Please don't use the {x}.", "I'm allergic to {x}.", "Keep the {x} out of it.",
           "No {x}, please.", "Without {x}, please.", "I can't eat {x}.", "Leave out the {x}.",
           "{X} is off limits for me.", "Don't use any {x}."]

# --------------------------------------------------------------------------------------
# user profile (diet + allergies = HARD, likes / dislikes = SOFT)
# --------------------------------------------------------------------------------------
ALLERGEN_WORD = {"nut-free": "nuts", "egg-free": "eggs", "dairy-free": "dairy", "gluten-free": "gluten"}
PROFILE_STYLE = ["labeled", "natural"]
PROFILE_LABELED = ["Profile: {body}", "My profile: {body}", "About me: {body}", "User profile - {body}", "Profile -> {body}"]
NATURAL_DIET = ["I'm {diet}.", "I follow a {diet} diet.", "I eat {diet}.", "I'm {diet}, by the way.", "FYI I'm {diet}."]
NATURAL_ALLERGY = ["I'm allergic to {a}.", "I have an allergy to {a}.", "I react badly to {a} (allergy).",
                   "Allergic to {a}.", "Note: {a} allergy."]
NATURAL_LIKE = ["I love {l}.", "I really like {l}.", "My favourite: {l}.", "Big fan of {l}.", "I enjoy {l}."]
NATURAL_DISLIKE = ["I'm not a fan of {d}.", "I don't really like {d}.", "I'd rather avoid {d} if possible.",
                   "Not big on {d}.", "Please, no {d} if you can avoid it."]


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]

# Extended banks; indices remain split-aware (Picker).
for _d, _name in {"pescatarian":"pescatarian", "peanut-free":"peanut-free", "tree-nut-free":"tree-nut-free", "sesame-free":"sesame-free", "soy-free":"soy-free", "fish-free":"fish-free", "shellfish-free":"shellfish-free"}.items():
    DIET[_d] = [f"It must be {_name}.", f"Please make it {_name}.", f"I need a {_name} dish.", f"The recipe has to be {_name}.", f"Only {_name} options, please."]
ALLERGEN_WORD.update({"peanut-free":"peanuts", "tree-nut-free":"tree nuts", "sesame-free":"sesame", "soy-free":"soy", "fish-free":"fish", "shellfish-free":"shellfish"})
for _t in ("spicy","tangy","chocolatey","fruity","garlicky","umami","herby","nutty","mild"):
    TASTE[_t]=[f"I want something {_t}.", f"I'm craving something {_t}.", f"It needs to taste {_t}.", f"Make it {_t}, please.", f"Looking for a {_t} dish."]
TEXTURE={t:[f"I'd like a {t} texture.",f"It should be {t}.",f"I'm after something {t}.",f"Please make it {t}.",f"The texture needs to be {t}."] for t in ("creamy","crunchy","soft","smooth","chewy")}
METHOD.update({
 "no_stovetop":["I can't use the stove.","No stovetop cooking.","The burners are unavailable.","Please avoid the hob.","Don't use a stove."],
 "microwave_only":["I can only heat food in the microwave.","Microwave or no heat, please.","No stove or oven; I only have a microwave.","The microwave is my only heating option.","If it needs heat, use the microwave only."],
 "no_blender":["I don't have a blender.","Nothing that requires blending.","Please don't use a blender.","No blender available.","It needs to work without a blender."],
 "no_deep_fry":["No deep frying.","Please don't deep-fry anything.","I want to avoid deep-frying.","Nothing deep-fried, please.","Deep frying isn't an option."]})
ACTIVE_TIME=["I can spend at most {t} minutes doing hands-on prep and cooking.","At most {t} minutes of active work; waiting is fine.","My hands-on time limit is {t} minutes.","I only have {t} minutes of active cooking time.","No more than {t} minutes of hands-on work."]
# Avoid false extra constraints from old banks.
NATURAL_DISLIKE[-1]="I'd prefer to avoid {d}, but it's not a dealbreaker."

# Whole-request structures, not independently shuffled fragments.
NATURAL_SPECIFIC=["Can I make {dish}{srv} with that?", "Would that be enough for {dish}{srv}?",
 "I'd like to make {dish}{srv}. Is anything missing?", "Do you think {dish}{srv} would work?",
 "Is {dish}{srv} possible with what I have?", "I'm trying to make {dish}{srv}. Can I do it without buying anything?",
 "Could I get away with making {dish}{srv}?", "Can you check if I have enough for {dish}{srv}?",
 "I was hoping to make {dish}{srv}. Would these ingredients work?", "Would it be possible to prepare {dish}{srv}?"]
NATURAL_OPEN=["What can I make{srv}?", "Any ideas for what I could cook{srv}?", "Could you suggest something{srv} using just this?",
 "What would you make with those ingredients{srv}?", "Is there anything I could put together{srv}?",
 "I'd rather not buy anything else. What can I make{srv}?", "Can you give me a recipe{srv} using what I have?",
 "Not sure what to make{srv}. Any suggestions?", "What could I do with all this{srv}?", "Can you think of a dish{srv} that uses what I already have?"]
NATURAL_STRUCTURE=["I've got {inventory}. {request} {constraints} {profile}",
 "{request} Here's what I have: {inventory}. {constraints} {profile}",
 "{constraints} {profile} I have {inventory}. {request}",
 "{profile} {request}\nWhat I have:\n{lines}\n{constraints}",
 "These are the ingredients I have: {inventory}. {profile} {constraints} {request}",
 "{inventory}. {request} {constraints} {profile}",
 "Here's my ingredient list:\n{lines}\n{profile} {request} {constraints}",
 "{request} I only have {inventory}. {profile} {constraints}",
 "{profile} My ingredients are {inventory}. {constraints} {request}",
 "{constraints} Here's everything available: {inventory}. {request} {profile}"]
# Strict exclusions, not fabricated allergy diagnoses.
EXCLUDE=["Please don't use {x}.", "Leave out {x}.", "I can't use {x}.", "No {x}, please.", "Keep {x} out of the recipe.", "Make it without {x}.", "Don't add any {x}.", "I need the recipe to exclude {x}.", "{X} is off limits.", "Avoid {x} entirely."]
