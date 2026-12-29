"""The web page. Run: python app.py"""
from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY from .env, so it must run before the agent import

import gradio as gr

from src.agent import Agent, make_client
from src.model import WasteClassifier

CHOICES = [("Clean and dry", "clean"), ("Greasy", "greasy"), ("Wet", "wet"),
           ("Drink carton", "drink carton")]
LIMITS = """**Good to know:** use one item per photo. Do not use this for food waste,
batteries, electronics or medical waste, because the model has no class for them.
The photo stays on this computer. Only text goes to Gemini."""


def advice_text(case):
    if case.waiting_for == "better photo":
        return f"### Please try another photo\n{case.question}"
    if case.rule is None:
        return ""
    return (f"## {case.rule['action'].upper()}\n{case.message}\n\n"
            f"**How to prepare it:** {case.rule['prepare']}\n\n"
            f"**Why:** {case.rule['why']}")


def show(case):
    """Turn a case into what each part of the page should display."""
    asking = case.waiting_for == "condition"
    return (
        case,
        case.prediction["scores"],
        gr.update(visible=asking),
        case.question if asking else "",
        gr.update(value=None),
        advice_text(case),
        "\n".join(f"{number}. {step}" for number, step in enumerate(case.steps, 1)),
    )


def build_page(agent):
    def check_photo(image):
        if image is None:
            raise gr.Error("Please upload a photo first.")
        return show(agent.start(image))

    def send_answer(case, condition):
        if condition is None:
            raise gr.Error("Please pick one answer.")
        return show(agent.answer(case, condition))

    def clear():
        return None, None, gr.update(visible=False), "", None, "", ""

    with gr.Blocks(title="Waste Sorter", analytics_enabled=False) as page:
        gr.Markdown("# Waste Sorter\nUpload a photo of one item to find out whether to "
                    "sell it, reuse it or bin it.")
        case = gr.State()
        with gr.Row():
            with gr.Column():
                photo = gr.Image(type="pil", sources=["upload"], label="Photo of one item")
                check = gr.Button("Check this item", variant="primary")
                gr.Markdown(LIMITS)
            with gr.Column():
                scores = gr.Label(label="What the model sees", num_top_classes=3)
                with gr.Group(visible=False) as question_box:
                    question = gr.Markdown(padding=True)
                    condition = gr.Radio(CHOICES, label="Your answer")
                    send = gr.Button("Send answer", variant="primary")
                advice = gr.Markdown()
                with gr.Accordion("What the agent did", open=False):
                    steps = gr.Markdown()

        outputs = [case, scores, question_box, question, condition, advice, steps]
        check.click(check_photo, photo, outputs)
        send.click(send_answer, [case, condition], outputs)
        # A new or removed photo clears the old answer.
        photo.input(clear, None, outputs)
    return page


if __name__ == "__main__":
    build_page(Agent(WasteClassifier(), make_client())).launch()
