"""Mixed trash: turns the items found in one photo into questions and a sorting plan.

The photo shows what the items are made of. It cannot show if a box is greasy or
if glass is cracked at the back, so we ask. The advice always comes from rules.json.
"""
from collections import Counter

from src.agent import RULES, kinds_of
from src.detector import BOX_CLASSES

NAMES = {name: name.capitalize() for name in BOX_CLASSES}
NAMES["battery"] = "Battery or electronics"

QUESTIONS = {
    "cardboard": "Is the cardboard clean, dirty or wet?",
    "glass": "Is any of the glass broken?",
    "metal": "What metal things are there?",
    "paper": "Is the paper clean, dirty or wet?",
    "plastic": "What plastic things are there?",
}
ACTIONS = ["sell", "reuse", "drop off", "bin"]  # the order of the plan


def count_materials(found):
    """Count the items of each material, for example {"glass": 2, "plastic": 1}."""
    counts = Counter(item["material"] for item in found)
    return {name: counts[name] for name in BOX_CLASSES if counts[name]}


def describe(counts):
    if not counts:
        return ""
    parts = [f"{count} {NAMES[name].lower()}" for name, count in counts.items()]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def choices(material):
    """The kinds the user can pick for a material, as {kind: rule}."""
    if material in ("food", "battery"):
        return {material: RULES["special"][material]}  # only one kind: no question
    return kinds_of(material)


def needs_question(material):
    return len(choices(material)) > 1


def make_plan(answers):
    """answers is {material: [kinds]}. Return {action: [(material, rule)]}."""
    plan = {action: [] for action in ACTIONS}
    used = set()
    for material, kinds in answers.items():
        for kind in kinds:
            rule = choices(material)[kind]
            if rule["label"] not in used or kind != "battery":  # list a battery only once
                plan[rule["action"]].append((material, rule))
            used.add(rule["label"])
    return {action: rules for action, rules in plan.items() if rules}
