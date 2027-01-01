"""Run from inside the online-demo folder:  python -m pytest"""
from src.agent import RULES
from src.detector import BOX_CLASSES, overlap, without_lids
from src.mixed import QUESTIONS, choices, count_materials, describe, make_plan, needs_question


def item(material, *box, score=0.9):
    return {"material": material, "score": score, "box": list(box)}


def test_overlap():
    assert overlap([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert overlap([0, 0, 10, 10], [20, 20, 30, 30]) == 0


def test_a_lid_on_a_jar_is_not_a_separate_item():
    jar, lid = item("glass", 0, 0, 100, 200), item("metal", 10, 0, 90, 30)
    can = item("metal", 150, 0, 200, 90)
    assert without_lids([jar, lid, can]) == [jar, can]


def test_count_and_describe():
    counts = count_materials([item("plastic", 0, 0, 1, 1), item("glass", 0, 0, 1, 1),
                              item("plastic", 5, 5, 6, 6)])
    assert counts == {"glass": 1, "plastic": 2}
    assert describe(counts) == "1 glass and 2 plastic"


def test_every_material_has_advice_and_a_question_when_needed():
    for name in BOX_CLASSES:
        assert choices(name)
        assert (name in QUESTIONS) == needs_question(name)


def test_broken_glass_goes_to_the_bin_and_clean_cardboard_is_sold():
    plan = make_plan({"glass": ["whole", "broken"], "cardboard": ["clean"], "food": ["food"]})
    assert list(plan) == ["sell", "reuse", "bin"]
    assert plan["sell"] == [("cardboard", RULES["cardboard"]["clean"])]
    assert ("glass", RULES["glass"]["broken"]) in plan["bin"]


def test_a_battery_is_listed_once():
    plan = make_plan({"metal": ["battery"], "plastic": ["battery"], "battery": ["battery"]})
    assert len(plan["drop off"]) == 1
