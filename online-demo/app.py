"""The online version of the Waste Sorter, made with Streamlit.

    python -m streamlit run online-demo/app.py      try it on this computer

Streamlit runs this file from top to bottom after every tap. Anything that must
be remembered between taps is kept in st.session_state.
"""
import base64
import io
import json

import streamlit as st

from src.agent import Agent, make_client
from src.config import CLASSES, ROOT
from src.data import load_photo
from src.mixed_page import mixed_page
from src.model import WasteClassifier
from src.pile import (CURRENCY, DEALER_MAP, add_item, items_to, mark_sold,
                      materials_to_sell, new_pile, remove_item, total_worth,
                      whatsapp_link)

HEADINGS = {"sell": "💰 Sell it", "reuse": "🔁 Reuse it",
            "bin": "🗑️ Bin it", "drop off": "📍 Drop it off"}
LIMITS = """**Good to know.** Use one item per photo here. The model knows six materials and can be
wrong, so correct it when it is. The advice is general, so follow your local rules.
Your photo is sent to this website to be checked, and the app does not save it to a file.
Your pile is saved in this browser."""

# Two small pieces of web page that Streamlit does not have. Python is on the
# server, so only JavaScript can reach the phone's camera and the browser's storage.

PHOTO_HTML = """
<label class="main">📷 Take a photo<input type="file" accept="image/*" capture="environment"></label>
<label>Choose a photo<input type="file" accept="image/*"></label>"""
PHOTO_CSS = """
label { display: block; box-sizing: border-box; width: 100%; margin-bottom: 8px; padding: 12px;
        border: 1px solid #15803d; border-radius: 10px; text-align: center; cursor: pointer;
        font-family: var(--st-font); color: var(--st-text-color); }
label.main { padding: 20px; background: #15803d; color: white; font-size: 1.2rem; font-weight: 600; }
label:focus-within { outline: 3px solid #86efac; }
input { position: absolute; opacity: 0; width: 1px; height: 1px; }
/* A laptop has no "take a photo" screen, so it only gets the second button. */
@media (hover: hover) and (pointer: fine) { label.main { display: none; } }"""
PHOTO_JS = """
export default function({ parentElement, setTriggerValue }) {
    for (const input of parentElement.querySelectorAll('input')) {
        input.onchange = async () => {
            const file = input.files[0];
            input.value = '';  // so the same photo can be picked again
            if (!file) return;
            try {
                // Make the photo smaller here, so it uploads fast on mobile data.
                const image = await createImageBitmap(file);
                const scale = Math.min(1, 1024 / Math.max(image.width, image.height));
                const canvas = document.createElement('canvas');
                canvas.width = Math.round(image.width * scale);
                canvas.height = Math.round(image.height * scale);
                canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
                setTriggerValue('photo', canvas.toDataURL('image/jpeg', 0.95));
            } catch (error) {
                setTriggerValue('photo', 'unreadable');
            }
        };
    }
}"""
STORAGE_JS = """
export default function({ data, setTriggerValue }) {
    const name = 'waste-sorter-pile';
    try {
        if (data.pile) localStorage.setItem(name, data.pile);
        else setTriggerValue('loaded', localStorage.getItem(name) || 'empty');
    } catch (error) {  // private browsing can block storage
        if (!data.pile) setTriggerValue('loaded', 'empty');
    }
}"""

photo_buttons = st.components.v2.component(
    "photo_buttons", html=PHOTO_HTML, css=PHOTO_CSS, js=PHOTO_JS)
browser_storage = st.components.v2.component("browser_storage", js=STORAGE_JS)


@st.cache_resource  # load the model once and share it between all visitors
def get_agent():
    return Agent(WasteClassifier(), make_client())


agent = get_agent()
memory = st.session_state
memory.setdefault("case", None)     # the item being checked now
memory.setdefault("photo", None)
memory.setdefault("problem", "")
memory.setdefault("added", False)   # is this item already in the pile?
memory.setdefault("pile", None)     # None until the browser sends the saved pile


# ----- what happens after each tap -----

def show_case(case):
    memory.case, memory.added, memory.problem = case, False, ""


def check_photo(file):
    try:
        image = load_photo(file)
    except (OSError, ValueError):
        memory.problem = "That file is not a photo I can open. Please try another one."
        return
    memory.photo = image
    show_case(agent.start(image))


def photo_sent():
    sent = memory.photo_buttons.photo
    if sent:
        # The browser sends "data:image/jpeg;base64,....". The photo is after the comma.
        check_photo(io.BytesIO(base64.b64decode(sent.partition(",")[2])))


def webcam_used():
    if memory.webcam is not None:
        check_photo(memory.webcam)


def pick_by_hand():
    memory.photo = None
    show_case(agent.start_without_photo())


def answer(value):
    show_case(agent.answer(memory.case, value))


def change_material():
    show_case(agent.ask_material(memory.case))


def save_item():
    memory.pile = add_item(memory.pile or new_pile(), memory.case.material, memory.case.rule)
    memory.added = True


def pile_loaded():
    if memory.pile is not None:
        return
    memory.pile = new_pile()
    try:
        saved = json.loads(memory.storage.loaded)
        if saved.keys() == memory.pile.keys():
            memory.pile = saved
    except (TypeError, ValueError, AttributeError):
        pass  # nothing saved yet, or it cannot be read: start with an empty pile


def sell_all(money):
    memory.pile = mark_sold(memory.pile, money)
    for name in CLASSES:
        memory[f"kg_{name}"] = None


def take_out(number):
    memory.pile = remove_item(memory.pile, number)


# ----- the two pages -----

def check_page():
    photo_buttons(key="photo_buttons", on_photo_change=photo_sent)
    if memory.problem:
        st.error(memory.problem)
    if memory.photo is not None:
        with st.container(key="photo"):
            st.image(memory.photo)
    if memory.case is not None:
        show_result(memory.case)

    st.button("No photo? Pick the item yourself", on_click=pick_by_hand, width="stretch")
    if st.toggle("Use the camera inside this page"):
        st.camera_input("Photo of one item", key="webcam", on_change=webcam_used)
    st.caption(LIMITS)


def show_result(case):
    if case.prediction:
        name, sure = case.prediction["material"], case.prediction["confidence"]
        if case.prediction["is_confident"]:
            st.write(f"The photo looks like **{name}** ({sure:.0%} sure).")
        else:
            st.write(f"I am not sure. My best guess is **{name}** ({sure:.0%}). Take a "
                     "clearer photo in good light, or pick the material below.")

    if case.waiting_for:
        st.subheader(case.question)
        for label, value in agent.choices(case):
            st.button(label, key=f"{case.waiting_for}_{value}", on_click=answer,
                      args=[value], width="stretch")

    if case.rule:
        show_advice(case)
        if case.rule["action"] != "bin":
            st.button("Added to my pile ✓" if memory.added else "Add to my pile",
                      type="primary", disabled=memory.added, on_click=save_item,
                      width="stretch")

    if case.prediction and case.waiting_for != "material":
        st.button("Wrong material? Change it", on_click=change_material, width="stretch")

    with st.expander("How the app decided"):
        if case.prediction:
            scores = case.prediction["scores"]
            for name in sorted(scores, key=scores.get, reverse=True)[:3]:
                st.progress(scores[name], text=f"{name}: {scores[name]:.0%}")
        st.markdown("\n".join(f"{n}. {step}" for n, step in enumerate(case.steps, 1)))


def show_advice(case):
    rule = case.rule
    # The key picks the colour of the card in style.css.
    with st.container(key="advice-" + rule["action"].replace(" ", "-")):
        st.subheader(HEADINGS[rule["action"]])
        st.write(f"**{rule['label']}**")
        if case.message:
            st.write(case.message)
        if rule.get("careful"):
            st.warning(f"**Be careful:** {rule['careful']}")
        st.write(f"**What to do:** {rule['prepare']}")
        if rule.get("ideas"):
            st.write("**Ideas to use it again:**\n"
                     + "\n".join(f"- {idea}" for idea in rule["ideas"]))
        st.write(f"**Why:** {rule['why']}")


def pile_page():
    pile = memory.pile or new_pile()
    if not pile["items"]:
        st.subheader("Your pile is empty")
        st.write("Check an item, then tap **Add to my pile**.")
    for action, title in [("sell", "To sell"), ("reuse", "To reuse"),
                          ("drop off", "To drop off")]:
        items = items_to(pile, action)
        if items:
            st.subheader(title)
            st.write("\n".join(f"- {item['label']} **x{item['count']}**" for item in items))
    if pile["sold_items"]:
        st.write(f"**Sold so far:** {pile['sold_items']} items "
                 f"for {CURRENCY} {pile['sold_money']:,.0f}")
    if materials_to_sell(pile):
        show_worth(pile)
    if pile["items"]:
        with st.expander("Remove something"):
            for number, item in enumerate(pile["items"]):
                st.button(f"Take out one: {item['label']}", key=f"remove_{number}",
                          on_click=take_out, args=[number], width="stretch")


def show_worth(pile):
    st.subheader("What is it worth?")
    st.write("Ask your scrap dealer for the rate, then type it here.")
    weights, rates = {}, {}
    for name in materials_to_sell(pile):
        left, right = st.columns(2)
        weights[name] = left.number_input(f"{name.capitalize()}: kg", min_value=0.0,
                                          value=None, key=f"kg_{name}")
        rates[name] = right.number_input(f"{CURRENCY} per kg", min_value=0.0,
                                         value=None, key=f"rate_{name}")
    money = total_worth((weights[name], rates[name]) for name in weights)
    st.subheader(f"About {CURRENCY} {money:,.0f}")
    st.link_button("Send my list on WhatsApp", whatsapp_link(pile, weights),
                   type="primary", width="stretch")
    st.link_button("Find a scrap dealer on the map", DEALER_MAP, width="stretch")
    st.button("I sold these", on_click=sell_all, args=[money], width="stretch")


st.set_page_config(page_title="Waste Sorter", page_icon=str(ROOT / "icon.png"))
st.html(ROOT / "style.css")
st.title("♻️ Waste Sorter", anchor=False)
st.write("Know what to sell, reuse, drop off or bin.")
check_tab, mixed_tab, pile_tab = st.tabs(["One item", "Mixed trash", "My pile"])
with check_tab:
    check_page()
with mixed_tab:
    mixed_page(photo_buttons)
with pile_tab:
    pile_page()
browser_storage(key="storage", on_loaded_change=pile_loaded,
                data={"pile": json.dumps(memory.pile) if memory.pile else None})
