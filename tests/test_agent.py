"""The agent is tested with a fake model and a fake Gemini, so no key is needed."""
from types import SimpleNamespace

import pytest
from google.genai import types

from src.agent import MATERIAL_NAMES, RULES, Agent, kinds_of
from src.config import CLASSES


class FakeClassifier:
    def __init__(self, material, is_confident=True):
        self.result = {"material": material, "confidence": 0.9 if is_confident else 0.3,
                       "is_confident": is_confident, "scores": {material: 0.9}}

    def classify(self, image):
        return self.result


class FakeGemini:
    """Gives the listed replies in order: a tool call (name, args), text or an error."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, model, contents, config):
        self.seen.append(list(contents))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        calls = reply if isinstance(reply, list) else [reply]
        parts = [types.Part(text=call) if isinstance(call, str) else
                 types.Part(function_call=types.FunctionCall(id="1", name=call[0], args=call[1]))
                 for call in calls]
        return types.GenerateContentResponse(candidates=[
            types.Candidate(content=types.Content(role="model", parts=parts))])


CLASSIFY, LOOK_UP = ("classify_photo", {}), ("look_up_rule", {})
ASK = ("ask_user", {"question": "Is it whole?"})


def test_every_rule_is_complete():
    assert set(RULES) == set(CLASSES) | {"special"} == set(MATERIAL_NAMES)
    for kinds in RULES.values():
        assert len(kinds) >= 2
        for rule in kinds.values():
            assert rule["action"] in {"sell", "reuse", "bin", "drop off"}
            assert rule["label"] and rule["prepare"] and rule["why"]


@pytest.mark.parametrize("material", CLASSES)
def test_works_without_gemini(material):
    agent = Agent(FakeClassifier(material))
    for kind in kinds_of(material):
        case = agent.start("photo")
        assert case.waiting_for == "kind" and case.rule is None
        case = agent.answer(case, kind)
        assert case.rule == kinds_of(material)[kind] and case.waiting_for is None


def test_unsure_model_asks_for_the_material_best_guess_first():
    agent = Agent(FakeClassifier("metal", is_confident=False))
    case = agent.start("photo")
    assert case.waiting_for == "material" and agent.choices(case)[0][1] == "metal"
    case = agent.answer(case, "plastic")
    assert case.waiting_for == "kind"
    assert agent.answer(case, "bottle").rule == RULES["plastic"]["bottle"]


def test_user_can_correct_a_wrong_answer():
    agent = Agent(FakeClassifier("glass"))
    case = agent.answer(agent.start("photo"), "whole")
    case = agent.answer(agent.ask_material(case), "special")
    assert agent.answer(case, "battery").rule["action"] == "drop off"


def test_works_without_a_photo():
    agent = Agent(FakeClassifier("glass"))
    case = agent.answer(agent.start_without_photo(), "paper")
    assert agent.answer(case, "greasy").rule["action"] == "bin"
    assert case.prediction is None


@pytest.mark.parametrize("material", ["metal", "plastic", "trash"])
def test_battery_is_offered_where_the_model_may_miss_it(material):
    assert kinds_of(material)["battery"]["action"] == "drop off"


def test_answer_must_be_one_of_the_choices():
    agent = Agent(FakeClassifier("glass"))
    with pytest.raises(ValueError):
        agent.answer(agent.start("photo"), "greasy")


def test_gemini_runs_the_whole_conversation():
    gemini = FakeGemini(CLASSIFY, ASK, LOOK_UP, "Wrap it, then bin it.")
    agent = Agent(FakeClassifier("glass"), gemini)
    case = agent.start("photo")
    assert case.waiting_for == "kind" and case.question == "Is it whole?"
    case = agent.answer(case, "broken")
    assert case.message == "Wrap it, then bin it." and case.rule["action"] == "bin"
    # The user's answer really was sent back to Gemini.
    assert gemini.seen[2][-1].parts[0].function_response.response == {"kind": "broken"}


def test_gemini_cannot_skip_the_question():
    case = Agent(FakeClassifier("paper"), FakeGemini(CLASSIFY, LOOK_UP, ASK)).start("photo")
    assert case.waiting_for == "kind" and case.rule is None


def test_correcting_gemini_answers_its_open_question():
    gemini = FakeGemini(CLASSIFY, ASK, ASK, LOOK_UP, "Done.")
    agent = Agent(FakeClassifier("glass"), gemini)
    case = agent.ask_material(agent.start("photo"))
    case = agent.answer(case, "metal")
    assert gemini.seen[2][-1].parts[0].function_response.response == {"material": "metal"}
    assert agent.answer(case, "can").rule == RULES["metal"]["can"]


@pytest.mark.parametrize("replies", [
    [ConnectionError("no internet")],
    [CLASSIFY, ConnectionError("limit reached")],
    ["Just bin it."],                  # answered without using the tools
    [CLASSIFY] * 20,                   # never finishes
    [CLASSIFY, ("made_up_tool", {}), ""],
    [CLASSIFY, [ASK, LOOK_UP]],        # a question mixed with another call
])
def test_falls_back_when_gemini_goes_wrong(replies):
    case = Agent(FakeClassifier("metal"), FakeGemini(*replies)).start("photo")
    assert case.waiting_for == "kind" and case.open_question is None
    assert "Gemini failed" in " ".join(case.steps)


def test_gemini_failing_after_the_question_still_gives_advice():
    agent = Agent(FakeClassifier("paper"), FakeGemini(CLASSIFY, ASK, ConnectionError()))
    case = agent.answer(agent.start("photo"), "wet")
    assert case.rule == RULES["paper"]["wet"]
