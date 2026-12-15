"""
Cooking in Systems -> video plan.

A SYSTEM is a reusable template: named slots + how they connect (a Mermaid flowchart).
A RECIPE fills the slots for one dish. The plan is built by code from (system, recipe), so the
video structure is always the same and only the content changes:

    title -> the system diagram (slot by slot) -> ingredients -> steps (b-roll / cards)
          -> "swap a slot" diagram -> outro

Recipe JSON (write it yourself, or let the LLM draft it from a dish name):
{
  "dish": "garlic ginger tofu bowl",
  "system": "base_sauce_protein",
  "slots": {"base": "rice", "sauce": "soy-ginger", "protein": "crispy tofu"},
  "ingredients": ["1 cup rice", "200 g firm tofu", "2 tbsp soy sauce", "1 tsp grated ginger"],
  "steps": [{"say": "Rinse the rice and cook it, lid on.", "minutes": 12,
             "broll": "a pot of rice gently steaming on a stove"},
            {"say": "Whisk soy, ginger and a little honey.", "card": "Whisk the sauce"}],
  "swap": {"slot": "protein", "options": ["chicken", "paneer", "fried egg"]},
  "tip": "Same three slots, new dish every night."
}
A step shows its "broll" prompt (Neodragon), else its "image" (your photo), else a text card.
"""
import re

SYSTEMS = {
    "hot_water": {"name": "Hot Water Cooking", "shape": "chain",
                  "slots": ["water", "starch", "flavour", "finish"],
                  "blurb": "boil water, add a starch, flavour it, finish it"},
    "base_sauce_protein": {"name": "Base + Sauce + Protein", "shape": "merge", "target": "Bowl",
                           "slots": ["base", "sauce", "protein"],
                           "blurb": "a base, a sauce and a protein meet in one bowl"},
    "stir_fry": {"name": "Stir-fry / One Pan", "shape": "chain",
                 "slots": ["oil", "aromatics", "veg", "protein", "sauce"],
                 "blurb": "hot pan, then each layer in order"},
    "steaming": {"name": "Steaming", "shape": "chain",
                 "slots": ["water", "base", "food", "seasoning"],
                 "blurb": "simmering water, a steamer, the food, then seasoning"},
    "tadka": {"name": "Tadka", "shape": "chain",
              "slots": ["fat", "seeds", "aromatics", "spices", "dish"],
              "blurb": "bloom spices in hot fat and pour them over the dish"},
    "slow_cook": {"name": "Slow Cooking (dump-style)", "shape": "merge", "target": "Pot",
                  "slots": ["liquid", "aromatics", "protein", "veg", "time"],
                  "blurb": "everything into one pot, then time does the work"},
}


def _label(s):
    return str(s).replace('"', "'").replace("\n", " ")


def system_diagram(system_key, slots):
    """Mermaid flowchart: one node per slot (node id = slot name, so focus works)."""
    sysd = SYSTEMS[system_key]
    names = sysd["slots"]
    lines = ["flowchart LR"]
    for n in names:
        v = slots.get(n)
        text = f"{n.replace('_', ' ').title()}" + (f"<br/><b>{_label(v)}</b>" if v else "")
        lines.append(f'  {n}(["{text}"])')
    if sysd["shape"] == "merge":
        lines.append(f'  result{{{{"{_label(sysd.get("target", "Dish"))}"}}}}')
        lines += [f"  {n} --> result" for n in names]
    else:
        lines.append("  " + " --> ".join(names))
    return "\n".join(lines)


def swap_diagram(system_key, slots, swap):
    slot = swap["slot"]
    opts = [o for o in swap.get("options", []) if o][:4]
    lines = ["flowchart LR", f'  {slot}(["{slot.title()}<br/><b>{_label(slots.get(slot, "?"))}</b>"])']
    ids = []
    for i, o in enumerate(opts):
        oid = f"opt{i}"
        ids.append(oid)
        lines.append(f'  {slot} -.-> {oid}["{_label(o)}"]')
    return "\n".join(lines), [[slot]] + [[i] for i in ids]


def validate_recipe(r):
    if r.get("system") not in SYSTEMS:
        raise ValueError(f"system must be one of {list(SYSTEMS)}")
    slots = r.get("slots") or {}
    missing = [s for s in SYSTEMS[r["system"]]["slots"] if not slots.get(s)]
    if missing:
        raise ValueError(f"slots missing values for {missing}")
    if not r.get("dish"):
        raise ValueError("dish is empty")
    steps = r.get("steps")
    if not isinstance(steps, list) or not steps or not all(isinstance(s, dict) and s.get("say") for s in steps):
        raise ValueError("steps must be a non-empty list of {say: ...}")
    if not isinstance(r.get("ingredients", []), list):
        raise ValueError("ingredients must be a list")
    return r


def build_plan(recipe, layout="landscape", channel="Cooking in Systems"):
    r = validate_recipe(dict(recipe))
    sysd = SYSTEMS[r["system"]]
    slots = r["slots"]
    names = sysd["slots"]
    filled = ", ".join(f"{n.replace('_', ' ')}: {slots[n]}" for n in names)
    scenes = [
        {"id": "title", "say": f"{r['dish'].capitalize()}. Built with the {sysd['name']} system.",
         "shot": {"type": "title", "kicker": channel, "title": r["dish"].title(), "subtitle": sysd["name"]}},
        {"id": "system",
         "say": f"The {sysd['name']} system: {sysd['blurb']}. Today, {filled}.",
         "shot": {"type": "mermaid", "heading": sysd["name"], "code": system_diagram(r["system"], slots),
                  "focus": [[n] for n in names] + ([["result"]] if sysd["shape"] == "merge" else [])}},
    ]
    if r.get("ingredients"):
        scenes.append({"id": "ingredients", "say": "Here's what you need.",
                       "min_seconds": 2.0 + 1.2 * len(r["ingredients"]),
                       "shot": {"type": "bullets", "heading": "You'll need", "items": r["ingredients"]}})
    for i, st in enumerate(r["steps"], 1):
        if st.get("broll"):
            shot = {"type": "broll", "prompt": st["broll"], "loop": st.get("loop", "boomerang")}
        elif st.get("image"):
            shot = {"type": "image", "path": st["image"]}
        else:
            shot = {"type": "title", "kicker": f"Step {i}", "title": st.get("card") or _short(st["say"])}
        sc = {"id": f"step{i}", "say": st["say"], "shot": shot}
        if st.get("minutes"):
            sc["badge"] = f"{st['minutes']} min"
        scenes.append(sc)
    if r.get("swap") and r["swap"].get("slot") in names and r["swap"].get("options"):
        code, focus = swap_diagram(r["system"], slots, r["swap"])
        opts = r["swap"]["options"]
        scenes.append({"id": "swap",
                       "say": f"Now swap the {r['swap']['slot']}: {_oxford(opts)}. Same system, a new dish.",
                       "shot": {"type": "mermaid", "heading": "Swap a slot", "code": code, "focus": focus}})
    scenes.append({"id": "outro", "say": r.get("tip") or "Learn the system once, cook a hundred dishes.",
                   "shot": {"type": "title", "title": r.get("tip") or "Same system, new dish.",
                            "subtitle": channel}})
    return {"title": r["dish"].title(), "style": "cooking", "layout": layout, "scenes": scenes,
            "source": {"planner": "cooking", "recipe": r}}


def _short(text, n=6):
    words = re.sub(r"[^\w\s'-]", "", text).split()
    return " ".join(words[:n]).capitalize()


def _oxford(items):
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


# ------------------------------------------------------------------ LLM drafting
SYSTEM_PROMPT = """You write short recipe plans for an animated cooking channel that teaches cooking as
reusable systems (templates with slots) instead of fixed recipes.

Given a dish and a system with named slots, return ONLY JSON:
{"dish": "...", "system": "<system key>",
 "slots": {"<slot>": "<short value>", ...},            every slot filled, 1-4 words each
 "ingredients": ["quantity + item", ...],              4-9 items
 "steps": [{"say": "one or two short spoken sentences", "minutes": 5,
            "broll": "calm visual of this step, ONE gentle motion, no hands, no text"}, ...],   3-6 steps
 "swap": {"slot": "<one slot>", "options": ["alternative 1", "alternative 2", "alternative 3"]},
 "tip": "one short closing line"}
Rules: plain home cooking, metric + cups ok, "minutes" only when there is waiting time,
broll prompts show food/pans/steam (e.g. "a pan of vegetables gently sizzling"), never people or hands."""


def draft_recipe(dish, system_key, llm, log=print):
    sysd = SYSTEMS[system_key]
    user = (f"Dish: {dish}\nSystem: {system_key} ({sysd['name']}: {sysd['blurb']})\n"
            f"Slots, in order: {', '.join(sysd['slots'])}")

    def check(obj):
        obj["system"] = system_key
        obj.setdefault("dish", dish)
        validate_recipe(obj)

    r = llm.ask_json(SYSTEM_PROMPT, user, check=check)
    if r is None:
        raise SystemExit("could not draft a recipe with the LLM - write one by hand (see examples/"
                         "recipe_tofu_bowl.json) and pass --recipe")
    return r
