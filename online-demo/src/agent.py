"""The agent: finds out what the item is, then gives the right advice.

Tools: classify_photo (our model), ask_user, look_up_rule (rules.json).

Gemini picks the tools and words the answer. The safety checks live inside the
tools, so Gemini cannot skip a question or invent a rule. If Gemini is missing
or fails, `finish_without_gemini` follows the same steps with plain code.
"""
import json
import logging
import os
from dataclasses import dataclass, field

from google import genai
from google.genai import types

from src.config import CLASSES, RULES_JSON

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_TURNS = 8
RULES = json.loads(RULES_JSON.read_text(encoding="utf-8"))

# What the user can pick when the model is unsure or wrong.
MATERIAL_NAMES = {name: name.capitalize() for name in CLASSES}
MATERIAL_NAMES["trash"] = "Mixed or dirty waste"
MATERIAL_NAMES["special"] = "Battery, medicine or food"

# The model has no battery class and may call one of these, so always offer it.
MAY_HIDE_A_BATTERY = {"metal", "plastic", "trash"}

MATERIAL_QUESTION = "What is it made of?"
KIND_QUESTION = "Which one is it?"

INSTRUCTIONS = """You help people get rid of one waste item from a photo.
1. Call classify_photo.
2. If is_confident is false, call ask_user to ask what the item is made of.
3. Call ask_user to ask which kind of item it is. The app shows the choices.
4. Call look_up_rule, then answer in at most three short, simple sentences.
Say something useful for this exact item. Do not just name the material.
Use only facts from the tools. Never give prices. Never change the rule's action."""


def tool(name, description, parameters=None):
    return types.FunctionDeclaration(
        name=name, description=description, parameters_json_schema=parameters)


TOOLS = types.Tool(function_declarations=[
    tool("classify_photo", "Name the material and say how sure the model is."),
    tool("ask_user", "Ask the user one question and wait for the answer.",
         {"type": "object", "properties": {"question": {"type": "string"}},
          "required": ["question"]}),
    tool("look_up_rule", "Get the advice for this kind of item."),
])


def kinds_of(material):
    """The kinds of item the user can pick for a material, as {name: rule}."""
    kinds = dict(RULES[material])
    if material in MAY_HIDE_A_BATTERY:
        kinds["battery"] = RULES["special"]["battery"]
    return kinds


@dataclass
class Case:
    """Everything known about one item."""
    image: object = None
    prediction: dict | None = None  # what the model said
    material: str | None = None     # what we believe: from the model or the user
    kind: str | None = None         # for example "whole" or "broken" glass
    rule: dict | None = None
    waiting_for: str | None = None  # "material", "kind" or None
    question: str = ""
    message: str = ""
    steps: list = field(default_factory=list)
    chat: list = field(default_factory=list)  # what Gemini has seen so far
    open_question: object = None              # Gemini's unanswered ask_user call


class Agent:
    def __init__(self, classifier, client=None):
        self.classifier = classifier
        self.client = client

    # ----- the three tools -----

    def classify_photo(self, case):
        if case.prediction is None and case.image is not None:
            case.prediction = self.classifier.classify(case.image)
            case.image = None  # the photo is not needed any more
            case.steps.append(f"Model: {case.prediction['material']}, "
                              f"{case.prediction['confidence']:.0%} sure")
            if case.prediction["is_confident"]:
                case.material = case.prediction["material"]
        if case.prediction is None:
            return {"material": case.material, "is_confident": case.material is not None}
        return {"material": case.material or case.prediction["material"],
                "confidence": round(case.prediction["confidence"], 2),
                "is_confident": case.material is not None}

    def ask_user(self, case, question):
        if case.prediction is None and case.material is None:
            return {"error": "Call classify_photo first."}
        if case.material is None:
            case.waiting_for = "material"
        elif case.kind is None:
            case.waiting_for = "kind"
        else:
            return {"error": "No question is needed. Call look_up_rule."}
        case.question = question
        case.steps.append(f"Asked the user about the {case.waiting_for}")
        return {"status": "waiting for the user"}

    def look_up_rule(self, case):
        if case.material is None:
            return {"error": "The material is not known. Ask the user."}
        if case.kind is None:
            return {"error": "Ask the user which kind of item it is first."}
        case.rule = kinds_of(case.material)[case.kind]
        case.steps.append(f"Looked up the rule: {case.rule['action']}")
        return case.rule

    # ----- what the user can do -----

    def start(self, image):
        return self.run(Case(image=image))

    def start_without_photo(self):
        case = Case(steps=["Started without a photo"])
        return self.ask_material(case)

    def ask_material(self, case):
        """The user has no photo, or says the model is wrong."""
        case.material = case.kind = case.rule = None
        case.message = ""
        case.waiting_for, case.question = "material", MATERIAL_QUESTION
        return case

    def choices(self, case):
        """The buttons to show for the open question, as (label, value) pairs."""
        if case.waiting_for == "kind":
            return [(rule["label"], name) for name, rule in kinds_of(case.material).items()]
        if case.waiting_for == "material":
            names = list(MATERIAL_NAMES)
            if case.prediction:  # put the model's best guesses first
                scores = case.prediction["scores"]
                names.sort(key=lambda name: -scores.get(name, -1))
            return [(MATERIAL_NAMES[name], name) for name in names]
        return []

    def answer(self, case, value):
        """Carry on after the user picks one of the choices."""
        if value not in [name for _, name in self.choices(case)]:
            raise ValueError(f"Unknown answer: {value}")
        asked = case.waiting_for
        if asked == "material":
            case.material = value
        else:
            case.kind = value
        case.waiting_for, case.question = None, ""
        case.steps.append(f"User answered: {value}")
        if case.open_question is not None:
            reply = self.reply_to(case.open_question, {asked: value})
            case.open_question = None
        else:
            reply = types.Part(text=f"The {asked} of my item is: {value}. What should I do?")
        if self.client is not None:
            case.chat.append(types.Content(role="user", parts=[reply]))
        return self.run(case)

    # ----- running a case -----

    def run(self, case):
        if self.client is None:
            return self.finish_without_gemini(case)
        try:
            self.run_gemini(case)
        except Exception:  # no internet, free limit reached, bad key, odd reply
            logging.exception("Gemini failed")
            case.steps.append("Gemini failed, so the fixed steps were used")
            return self.finish_without_gemini(case)
        return case

    def run_gemini(self, case):
        if not case.chat:
            case.chat.append(types.Content(role="user", parts=[
                types.Part(text="I took a photo of one item. What should I do with it?")]))
        for _ in range(MAX_TURNS):
            reply = self.client.models.generate_content(
                model=GEMINI_MODEL, contents=case.chat,
                config=types.GenerateContentConfig(
                    system_instruction=INSTRUCTIONS, tools=[TOOLS], temperature=0))
            case.chat.append(reply.candidates[0].content)
            calls = reply.function_calls
            if not calls:
                if case.rule is None or not reply.text:
                    raise RuntimeError("Gemini stopped before looking up a rule")
                case.message = reply.text.strip()
                return
            answers = []
            for call in calls:
                result = self.use_tool(case, call)
                if case.waiting_for:
                    # Stop here. `answer` continues once the user has replied.
                    if len(calls) > 1:
                        raise RuntimeError("Gemini asked a question alongside other calls")
                    case.open_question = call
                    return
                answers.append(self.reply_to(call, result))
            case.chat.append(types.Content(role="user", parts=answers))
        raise RuntimeError("Gemini used too many turns")

    def use_tool(self, case, call):
        if call.name == "classify_photo":
            return self.classify_photo(case)
        if call.name == "ask_user":
            return self.ask_user(case, (call.args or {}).get("question") or KIND_QUESTION)
        if call.name == "look_up_rule":
            return self.look_up_rule(case)
        return {"error": f"There is no tool called {call.name}."}

    @staticmethod
    def reply_to(call, result):
        return types.Part(function_response=types.FunctionResponse(
            id=call.id, name=call.name, response=result))

    def finish_without_gemini(self, case):
        """The same decisions as plain code: classify, check, ask, look up."""
        # Forget Gemini's half-finished chat, so it is not used again.
        case.chat, case.open_question = [], None
        case.waiting_for, case.question = None, ""
        self.classify_photo(case)
        if case.material is None:
            self.ask_user(case, MATERIAL_QUESTION)
        elif case.kind is None:
            self.ask_user(case, KIND_QUESTION)
        else:
            self.look_up_rule(case)
        return case


def make_client():
    """Connect to Gemini if a key is set. Otherwise the fixed steps are used."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=20_000))
