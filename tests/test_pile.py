from urllib.parse import unquote

from src.agent import RULES
from src.pile import (add_item, mark_sold, materials_to_sell, new_pile,
                      remove_item, total_worth, whatsapp_link)

CAN, JAR = RULES["metal"]["can"], RULES["glass"]["whole"]


def full_pile():
    pile = add_item(new_pile(), "metal", CAN)
    return add_item(add_item(pile, "metal", CAN), "glass", JAR)


def test_same_item_is_counted_not_repeated():
    assert [item["count"] for item in full_pile()["items"]] == [2, 1]
    assert materials_to_sell(full_pile()) == ["metal"]  # the jar is for reuse


def test_remove_takes_out_one():
    pile = remove_item(full_pile(), 0)
    assert pile["items"][0]["count"] == 1
    assert len(remove_item(pile, 0)["items"]) == 1


def test_worth_ignores_empty_boxes():
    assert total_worth([(2, 100), (None, 50), (3, None), (-1, 10)]) == 200


def test_selling_keeps_the_reuse_items():
    pile = mark_sold(full_pile(), 200)
    assert [item["material"] for item in pile["items"]] == ["glass"]
    assert pile["sold_items"] == 2 and pile["sold_money"] == 200


def test_whatsapp_message_lists_only_what_is_for_sale():
    text = unquote(whatsapp_link(full_pile(), {"metal": 1.5}))
    assert "Metal (about 1.5 kg): " + CAN["label"] + " x2" in text
    assert "jar" not in text
