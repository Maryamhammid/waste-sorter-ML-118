"""The agent is tested with a fake model and a fake Gemini, so no key is needed."""
from types import SimpleNamespace

import pytest
from google.genai import types

from src.agent import CONDITIONS, NEEDS_CONDITION, RULES, Agent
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
ASK = ("ask_user", {"question": "Is it greasy?"})


def test_every_class_has_complete_rules():
    assert set(RULES) == set(CLASSES)
    for material, rules in RULES.items():
        assert set(rules) == (set(CONDITIONS) if material in NEEDS_CONDITION else {"any"})
        for rule in rules.values():
            assert rule["action"] in {"sell", "reuse", "bin"}
            assert rule["prepare"] and rule["why"]


@pytest.mark.parametrize("material", CLASSES)
def test_works_without_gemini(material):
    agent = Agent(FakeClassifier(material))
    case = agent.start("photo")
    if material in NEEDS_CONDITION:
        assert case.waiting_for == "condition" and case.rule is None
        case = agent.answer(case, "greasy")
        assert case.rule["action"] == "bin"
    assert case.rule and case.message and case.waiting_for is None


def test_unsure_model_asks_for_a_better_photo():
    case = Agent(FakeClassifier("metal", is_confident=False)).start("photo")
    assert case.waiting_for == "better photo" and case.rule is None


def test_gemini_runs_the_whole_conversation():
    gemini = FakeGemini(CLASSIFY, ASK, LOOK_UP, "Bin it.")
    agent = Agent(FakeClassifier("cardboard"), gemini)
    case = agent.start("photo")
    assert case.waiting_for == "condition" and case.question == "Is it greasy?"
    case = agent.answer(case, "greasy")
    assert case.message == "Bin it." and case.rule["action"] == "bin"
    # The user's answer really was sent back to Gemini.
    assert gemini.seen[2][-1].parts[0].function_response.response == {"answer": "greasy"}


def test_gemini_cannot_skip_the_question():
    case = Agent(FakeClassifier("paper"), FakeGemini(CLASSIFY, LOOK_UP, ASK)).start("photo")
    assert case.waiting_for == "condition" and case.rule is None


@pytest.mark.parametrize("replies", [
    [ConnectionError("no internet")],
    [CLASSIFY, ConnectionError("limit reached")],
    ["Just bin it."],                  # answered without using the tools
    [CLASSIFY] * 20,                   # never finishes
    [CLASSIFY, ("made_up_tool", {}), ""],
])
def test_falls_back_when_gemini_goes_wrong(replies):
    case = Agent(FakeClassifier("metal"), FakeGemini(*replies)).start("photo")
    assert case.rule == RULES["metal"]["any"]
    assert "metal" in case.message


def test_gemini_failing_after_the_question_still_gives_advice():
    agent = Agent(FakeClassifier("paper"), FakeGemini(CLASSIFY, ASK, ConnectionError()))
    case = agent.answer(agent.start("photo"), "wet")
    assert case.rule == RULES["paper"]["wet"]


def test_question_mixed_with_other_calls_falls_back():
    case = Agent(FakeClassifier("paper"), FakeGemini(CLASSIFY, [ASK, LOOK_UP])).start("photo")
    assert case.waiting_for == "condition" and case.open_question is None
