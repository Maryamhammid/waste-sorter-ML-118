"""The agent: decides what to do next with a photo, using three tools.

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

from src.config import RULES_JSON

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_TURNS = 8
CONDITIONS = ["clean", "greasy", "wet", "drink carton"]
NEEDS_CONDITION = {"cardboard", "paper"}
RULES = json.loads(RULES_JSON.read_text(encoding="utf-8"))

BETTER_PHOTO = ("I am not sure what this is. Please upload a clearer photo of one "
                "item, close up, in good light and on a plain background.")
CONDITION_QUESTION = "What is the item like: clean and dry, greasy, wet, or a drink carton?"

INSTRUCTIONS = """You help people get rid of one waste item from a photo.
1. Call classify_photo.
2. If is_confident is false, call ask_user to request a clearer photo.
3. If the material is paper or cardboard, call ask_user to ask whether the item
   is clean and dry, greasy, wet, or a drink carton.
4. Call look_up_rule, then answer in at most three short, simple sentences.
Use only facts from the tools. Never give prices. Never change the rule's action."""


def tool(name, description, parameters=None):
    return types.FunctionDeclaration(
        name=name, description=description, parameters_json_schema=parameters)


TOOLS = types.Tool(function_declarations=[
    tool("classify_photo", "Name the material in the photo and say how sure the model is."),
    tool("ask_user", "Ask the user one question and wait for the answer.",
         {"type": "object", "properties": {"question": {"type": "string"}},
          "required": ["question"]}),
    tool("look_up_rule", "Get the sell, reuse or bin rule for the classified item."),
])


@dataclass
class Case:
    """Everything known about one photo."""
    image: object
    prediction: dict | None = None
    condition: str | None = None
    rule: dict | None = None
    waiting_for: str | None = None  # "condition", "better photo" or None
    question: str = ""
    message: str = ""
    steps: list = field(default_factory=list)
    chat: list = field(default_factory=list)        # what Gemini has seen so far
    open_question: object = None                    # Gemini's unanswered ask_user call


class Agent:
    def __init__(self, classifier, client=None):
        self.classifier = classifier
        self.client = client

    # ----- the three tools -----

    def classify_photo(self, case):
        if case.prediction is None:
            case.prediction = self.classifier.classify(case.image)
            case.steps.append(f"Model: {case.prediction['material']}, "
                              f"{case.prediction['confidence']:.0%} sure")
        return {"material": case.prediction["material"],
                "confidence": round(case.prediction["confidence"], 2),
                "is_confident": case.prediction["is_confident"]}

    def ask_user(self, case, question):
        if case.prediction is None:
            return {"error": "Call classify_photo first."}
        if not case.prediction["is_confident"]:
            case.waiting_for = "better photo"
        elif case.prediction["material"] in NEEDS_CONDITION and case.condition is None:
            case.waiting_for = "condition"
        else:
            return {"error": "No question is needed. Call look_up_rule."}
        case.question = question
        case.steps.append(f"Asked the user about: {case.waiting_for}")
        return {"status": "waiting for the user"}

    def look_up_rule(self, case):
        if case.prediction is None:
            return {"error": "Call classify_photo first."}
        if not case.prediction["is_confident"]:
            return {"error": "Not confident. Ask for a clearer photo."}
        material = case.prediction["material"]
        if material in NEEDS_CONDITION and case.condition is None:
            return {"error": "Ask the user about the item's condition first."}
        case.rule = RULES[material][case.condition or "any"]
        case.steps.append(f"Looked up the rule: {case.rule['action']}")
        return case.rule

    # ----- running a case -----

    def start(self, image):
        return self.run(Case(image=image))

    def answer(self, case, condition):
        """Carry on after the user says what the paper or cardboard is like."""
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown condition: {condition}")
        case.condition, case.waiting_for, case.question = condition, None, ""
        case.steps.append(f"User answered: {condition}")
        if case.open_question is not None:
            case.chat.append(types.Content(role="user", parts=[
                self.reply_to(case.open_question, {"answer": condition})]))
            case.open_question = None
        return self.run(case)

    def run(self, case):
        if self.client is None:
            if not case.steps:
                case.steps.append("No Gemini key, so the fixed steps are used")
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
                types.Part(text="I uploaded a photo of one item. What should I do with it?")]))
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
            return self.ask_user(case, (call.args or {}).get("question") or CONDITION_QUESTION)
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
        if not case.prediction["is_confident"]:
            self.ask_user(case, BETTER_PHOTO)
        elif case.prediction["material"] in NEEDS_CONDITION and case.condition is None:
            self.ask_user(case, CONDITION_QUESTION)
        else:
            rule = self.look_up_rule(case)
            case.message = (f"This looks like {case.prediction['material']}. "
                            f"Advice: {rule['action']}.")
        return case


def make_client():
    """Connect to Gemini if a key is set. Otherwise the fixed steps are used."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=20_000))
