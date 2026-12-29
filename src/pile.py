"""My pile: the things a user is keeping at home to sell, reuse or drop off.

The pile is a plain dictionary, saved in the user's own browser. The app has no
prices of its own: the user types the rate that their scrap dealer offers.
"""
from urllib.parse import quote

from src.config import CLASSES

CURRENCY = "Rs"
DEALER_MAP = ("https://www.google.com/maps/search/?api=1&query="
              + quote("scrap dealer near me"))


def new_pile():
    return {"items": [], "sold_items": 0, "sold_money": 0}


def add_item(pile, material, rule):
    """Return a new pile with one more of this item."""
    items = [dict(item) for item in pile["items"]]
    for item in items:
        if (item["material"], item["label"]) == (material, rule["label"]):
            item["count"] += 1
            break
    else:
        items.append({"material": material, "label": rule["label"],
                      "action": rule["action"], "count": 1})
    return {**pile, "items": items}


def remove_item(pile, number):
    """Return a new pile with one less of the item at this position."""
    items = [dict(item) for item in pile["items"]]
    items[number]["count"] -= 1
    return {**pile, "items": [item for item in items if item["count"] > 0]}


def items_to(pile, action):
    return [item for item in pile["items"] if item["action"] == action]


def materials_to_sell(pile):
    found = {item["material"] for item in items_to(pile, "sell")}
    return [name for name in CLASSES if name in found]


def total_worth(weights_and_rates):
    """Add up weight x rate. Empty or negative boxes count as zero."""
    return sum(max(kg or 0, 0) * max(rate or 0, 0) for kg, rate in weights_and_rates)


def mark_sold(pile, money):
    """Take the sell items out of the pile and add them to the totals."""
    count = sum(item["count"] for item in items_to(pile, "sell"))
    return {"items": [item for item in pile["items"] if item["action"] != "sell"],
            "sold_items": pile["sold_items"] + count,
            "sold_money": round(pile["sold_money"] + money, 2)}


def whatsapp_link(pile, weights):
    """A link that opens WhatsApp with the sell list already typed."""
    lines = ["Hello, I have this scrap to sell:"]
    for material in materials_to_sell(pile):
        names = ", ".join(f"{item['label']} x{item['count']}"
                          for item in items_to(pile, "sell") if item["material"] == material)
        kg = weights.get(material)
        weight = f" (about {kg:g} kg)" if kg and kg > 0 else ""
        lines.append(f"- {material.capitalize()}{weight}: {names}")
    lines.append("What rate do you give, and when can you collect it?")
    return "https://wa.me/?text=" + quote("\n".join(lines))
