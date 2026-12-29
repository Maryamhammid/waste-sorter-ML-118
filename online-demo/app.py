"""The phone-friendly web app.

    python app.py           open it on this computer
    python app.py --phone   also make an https link that any phone can open
    python app.py --wifi    let phones on the same Wi-Fi open it
"""
import sys

from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY from .env, so it must run before the agent import

import gradio as gr

from src.agent import Agent, make_client
from src.config import CLASSES, ROOT
from src.data import load_photo
from src.model import WasteClassifier
from src.pile import (CURRENCY, DEALER_MAP, add_item, items_to, mark_sold,
                      materials_to_sell, new_pile, remove_item, total_worth,
                      whatsapp_link)

HEADINGS = {"sell": "💰 Sell it", "reuse": "🔁 Reuse it",
            "bin": "🗑️ Bin it", "drop off": "📍 Drop it off"}
LIMITS = """**Good to know.** Use one item per photo. The model knows six materials and can be
wrong, so correct it when it is. The advice is general, so follow your local rules.

**Your photo** goes to the computer that runs this app (the phone link passes through
Gradio's server). Gemini gets text only. **Your pile** is saved in this browser."""

# Makes the button open the phone's camera instead of the photo gallery.
OPEN_CAMERA = """() => {
    const mark = () => {  // Gradio puts the hidden file box just before the button
        const box = document.querySelector('#camera')?.previousElementSibling;
        if (box?.type === 'file') box.setAttribute('capture', 'environment');
    };
    mark();
    new MutationObserver(mark).observe(document.body, {childList: true, subtree: true});
}"""
# On a small screen the question and advice are below the photo, so move to them.
SCROLL = """() => setTimeout(() =>
    document.querySelector('#seen')?.scrollIntoView({behavior: 'smooth'}), 200)"""


# ----- text for the page -----

def advice_text(case):
    if case.rule is None:
        return ""
    rule = case.rule
    parts = [f"## {HEADINGS[rule['action']]}", f"**{rule['label']}**"]
    if case.message:
        parts.append(case.message)
    if rule.get("careful"):
        parts.append(f"> ⚠️ **Be careful:** {rule['careful']}")
    parts.append(f"**What to do:** {rule['prepare']}")
    if rule.get("ideas"):
        parts.append("**Ideas to use it again:**\n"
                     + "\n".join(f"- {idea}" for idea in rule["ideas"]))
    parts.append(f"**Why:** {rule['why']}")
    return "\n\n".join(parts)


def advice_colour(case):
    """The name of the card colour in style.css, for example "drop-off"."""
    return [case.rule["action"].replace(" ", "-")] if case.rule else []


def seen_text(case):
    """One line about what the model saw. The user can correct it."""
    if case.prediction is None:
        return ""
    name, sure = case.prediction["material"], case.prediction["confidence"]
    if not case.prediction["is_confident"]:
        return (f"I am not sure. My best guess is **{name}** ({sure:.0%}). Take a clearer "
                "photo in good light, or pick the material below.")
    return f"The photo looks like **{name}** ({sure:.0%} sure)."


def pile_text(pile):
    if not pile["items"]:
        text = "### Your pile is empty\nCheck an item, then tap **Add to my pile**."
    else:
        text = ""
        for action, title in [("sell", "To sell"), ("reuse", "To reuse"),
                              ("drop off", "To drop off")]:
            items = items_to(pile, action)
            if items:
                text += f"### {title}\n" + "\n".join(
                    f"- {item['label']} **x{item['count']}**" for item in items) + "\n\n"
    if pile["sold_items"]:
        text += f"\n\n**Sold so far:** {pile['sold_items']} items"
        if pile["sold_money"]:
            text += f" for {CURRENCY} {pile['sold_money']:,.0f}"
    return text


def links(pile, weights):
    return (f'<a class="link-button" href="{whatsapp_link(pile, weights)}" target="_blank" '
            f'rel="noopener">Send my list on WhatsApp</a>'
            f'<a class="link-button plain" href="{DEALER_MAP}" target="_blank" '
            f'rel="noopener">Find a scrap dealer on the map</a>')


# ----- the page -----

def build_page(agent):
    def show(case):
        """Turn a case into what each part of the Check page should display."""
        asking = case.waiting_for is not None
        can_save = case.rule is not None and case.rule["action"] != "bin"
        return {
            state: case,
            seen: seen_text(case),
            wrong: gr.update(visible=case.prediction is not None and
                             case.waiting_for != "material"),
            question_box: gr.update(visible=asking),
            question: f"### {case.question}",
            choice: gr.update(choices=agent.choices(case), value=None),
            advice: gr.update(value=advice_text(case), visible=case.rule is not None,
                              elem_classes=advice_colour(case)),
            save: gr.update(visible=can_save, value="Add to my pile", interactive=True),
            details: gr.update(visible=True),
            scores: case.prediction["scores"] if case.prediction else None,
            steps: "\n".join(f"{n}. {step}" for n, step in enumerate(case.steps, 1)),
        }

    def open_photo(path):
        try:
            return load_photo(path)
        except OSError:
            raise gr.Error("That file is not a photo I can open. Please try again.")

    def check_photo(path):
        if path is None:  # the photo was removed
            return clear()
        return show(agent.start(open_photo(path)))

    def check_camera(path):
        image = open_photo(path)
        return {photo: image, **show(agent.start(image))}

    def pick_by_hand():
        return {photo: None, **show(agent.start_without_photo())}

    def answer(case, value):
        return show(agent.answer(case, value))

    def clear():
        return {state: None, seen: "", wrong: gr.update(visible=False),
                question_box: gr.update(visible=False), question: "",
                choice: gr.update(choices=[], value=None),
                advice: gr.update(value="", visible=False),
                save: gr.update(visible=False), details: gr.update(visible=False),
                scores: None, steps: ""}

    def save_item(case, saved):
        return add_item(saved, case.material, case.rule), gr.update(
            value="Added to my pile ✓", interactive=False)

    def show_pile(saved, *numbers):
        selling = materials_to_sell(saved)
        weights = dict(zip(CLASSES, numbers[::2]))
        labels = [(f"{item['label']} x{item['count']}", number)
                  for number, item in enumerate(saved["items"])]
        return [pile_text(saved), gr.update(visible=bool(selling)),
                *[gr.update(visible=name in selling) for name in CLASSES],
                links(saved, weights), gr.update(visible=bool(labels)),
                gr.update(choices=labels, value=None), show_total(saved, *numbers)]

    def money(saved, numbers):
        selling = materials_to_sell(saved)
        pairs = zip(CLASSES, numbers[::2], numbers[1::2])
        return total_worth((kg, rate) for name, kg, rate in pairs if name in selling)

    def show_total(saved, *numbers):
        return f"## About {CURRENCY} {money(saved, numbers):,.0f}"

    def sell_all(saved, *numbers):
        weights_cleared = [None if n % 2 == 0 else rate for n, rate in enumerate(numbers)]
        return [mark_sold(saved, money(saved, numbers)), *weights_cleared]

    def take_out(saved, number):
        return saved if number is None else remove_item(saved, number)

    with gr.Blocks(title="Waste Sorter", analytics_enabled=False) as page:
        state = gr.State()
        # A fixed key and secret, so the pile is still there after a restart.
        pile = gr.BrowserState(new_pile(), storage_key="waste-sorter-pile",
                               secret="waste-sorter")
        gr.Markdown("# ♻️ Waste Sorter\nKnow what to sell, reuse, drop off or bin.",
                    elem_id="title")
        with gr.Tab("Check an item"):
            camera = gr.UploadButton("📷 Take a photo", file_types=["image"],
                                     variant="primary", elem_id="camera")
            photo = gr.Image(type="filepath", sources=["upload", "webcam"], height=260,
                             label="Photo of one item", elem_id="photo", buttons=[],
                             webcam_options=gr.WebcamOptions(mirror=False))
            by_hand = gr.Button("No photo? Pick the item yourself", size="sm")
            seen = gr.Markdown(elem_id="seen")
            with gr.Group(visible=False, elem_id="question") as question_box:
                question = gr.Markdown(padding=True)
                choice = gr.Radio([], show_label=False, elem_id="choice")
            advice = gr.Markdown(elem_id="advice", visible=False)
            save = gr.Button("Add to my pile", variant="primary", visible=False)
            wrong = gr.Button("Wrong material? Change it", size="sm", visible=False)
            with gr.Accordion("How the app decided", open=False, visible=False) as details:
                scores = gr.Label(label="What the model sees", num_top_classes=3)
                steps = gr.Markdown()
            gr.Markdown(LIMITS, elem_id="limits")

        with gr.Tab("My pile") as pile_tab:
            pile_view = gr.Markdown()
            with gr.Group(visible=False) as sell_box:
                gr.Markdown("### What is it worth?\nAsk your scrap dealer for the rate, "
                            "then type it here.", padding=True)
                rows, numbers = [], []
                for name in CLASSES:
                    with gr.Row(visible=False, elem_classes="rate-row") as row:
                        numbers.append(gr.Number(label=f"{name.capitalize()}: kg",
                                                 value=None, minimum=0, min_width=100))
                        numbers.append(gr.Number(label=f"{CURRENCY} per kg",
                                                 value=None, minimum=0, min_width=100))
                    rows.append(row)
                total = gr.Markdown(padding=True)
                link_view = gr.HTML(padding=True)
                sold = gr.Button("I sold these")
            with gr.Accordion("Remove something", open=False, visible=False) as remove_box:
                remove = gr.Dropdown([], label="Tap an item to take one out", value=None)

        check_parts = [state, seen, wrong, question_box, question, choice, advice, save,
                       details, scores, steps]
        pile_parts = [pile_view, sell_box, *rows, link_view, remove_box, remove, total]

        camera.upload(check_camera, camera, [photo, *check_parts]).success(None, js=SCROLL)
        photo.input(check_photo, photo, check_parts).success(None, js=SCROLL)
        by_hand.click(pick_by_hand, None, [photo, *check_parts]).success(None, js=SCROLL)
        choice.input(answer, [state, choice], check_parts).success(None, js=SCROLL)
        wrong.click(lambda case: show(agent.ask_material(case)), state, check_parts)
        save.click(save_item, [state, pile], [pile, save])

        gr.on([page.load, pile.change, pile_tab.select], show_pile, [pile, *numbers],
              pile_parts, show_progress="hidden")
        for number in numbers:
            number.change(show_pile, [pile, *numbers], pile_parts, show_progress="hidden")
        sold.click(sell_all, [pile, *numbers], [pile, *numbers])
        remove.input(take_out, [pile, remove], pile)
        page.load(None, js=OPEN_CAMERA)
    return page


if __name__ == "__main__":
    build_page(Agent(WasteClassifier(), make_client())).launch(
        share="--phone" in sys.argv,
        server_name="0.0.0.0" if "--wifi" in sys.argv else None,
        pwa=True,  # lets a phone add the app to its home screen
        favicon_path=ROOT / "icon.png",
        css_paths=ROOT / "style.css",
        theme=gr.themes.Soft(primary_hue="green"),
        footer_links=[],
        max_file_size="20mb",
    )
