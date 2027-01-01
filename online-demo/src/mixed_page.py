"""The "Mixed trash" page: one photo with many items."""
import base64
import io

import streamlit as st

from src.data import load_photo
from src.detector import BOX_CLASSES, WasteDetector, draw_boxes
from src.mixed import (NAMES, QUESTIONS, choices, count_materials, describe, make_plan,
                       needs_question)
from src.pile import add_item, new_pile

TITLES = {"sell": "💰 Sell", "reuse": "🔁 Reuse", "drop off": "📍 Drop off", "bin": "🗑️ Bin"}


@st.cache_resource  # load the model once and share it between all visitors
def get_detector():
    return WasteDetector()


def photo_sent():
    memory = st.session_state
    sent = memory.mixed_photo.photo
    if not sent:
        return
    memory.mixed_problem = ""
    try:
        # The browser sends "data:image/jpeg;base64,....". The photo is after the comma.
        image = load_photo(io.BytesIO(base64.b64decode(sent.partition(",")[2])))
    except (OSError, ValueError):
        memory.mixed_problem = "That file is not a photo I can open. Please try another one."
        return
    found = get_detector().find(image)
    memory.mixed = {"picture": draw_boxes(image, found), "counts": count_materials(found),
                    "number": memory.get("mixed", {}).get("number", 0) + 1, "saved": False}


def mixed_page(photo_buttons):
    memory = st.session_state
    st.write("Spread the trash out so that nothing is hidden, then take one photo.")
    photo_buttons(key="mixed_photo", on_photo_change=photo_sent)
    if memory.get("mixed_problem"):
        st.error(memory.mixed_problem)
    if "mixed" not in memory:
        return
    case = memory.mixed
    number = case["number"]  # a new photo gets new buttons, with nothing picked yet
    st.image(case["picture"])

    # Step 1: say what was found, and let the user correct it.
    if case["counts"]:
        st.subheader("I found " + describe(case["counts"]))
    else:
        st.subheader("I could not find any waste")
        st.write("Go closer or use better light, or tap what you have below.")
    materials = st.pills("Is this right? Tap to add or remove.", BOX_CLASSES,
                         selection_mode="multi", default=list(case["counts"]),
                         format_func=NAMES.get, key=f"materials_{number}")

    # Step 2: ask about each material, because a photo cannot show everything.
    answers = {}
    for material in sorted(materials, key=BOX_CLASSES.index):
        kinds = choices(material)
        if needs_question(material):
            answers[material] = st.pills(
                f"**{NAMES[material]}:** {QUESTIONS[material]} Pick all that fit.",
                list(kinds), selection_mode="multi",
                format_func=lambda kind, kinds=kinds: kinds[kind]["label"],
                key=f"kinds_{material}_{number}")
        else:
            answers[material] = list(kinds)
    if not answers:
        return
    missing = [NAMES[name].lower() for name, picked in answers.items() if not picked]
    if missing:
        st.info("Answer about: " + ", ".join(missing))
        return

    # Step 3: the sorting plan.
    show_plan(make_plan(answers))
    save_button(case, answers)


def show_plan(plan):
    st.subheader("Your sorting plan")
    for action, rules in plan.items():
        with st.container(key="advice-" + action.replace(" ", "-") + "-mixed"):
            st.subheader(TITLES[action])
            for material, rule in rules:
                st.write(f"**{NAMES[material]}: {rule['label']}**")
                if rule.get("careful"):
                    st.warning(f"**Be careful:** {rule['careful']}")
                st.write(rule["prepare"])


def save_button(case, answers):
    def save():
        pile = st.session_state.pile or new_pile()
        for material, kinds in answers.items():
            # With one kind we know how many there are. With more kinds, count one of each.
            count = case["counts"].get(material, 1) if len(kinds) == 1 else 1
            for kind in kinds:
                rule = choices(material)[kind]
                for _ in range(count if rule["action"] != "bin" else 0):
                    pile = add_item(pile, material, rule)
        st.session_state.pile = pile
        case["saved"] = True

    if any(choices(m)[k]["action"] != "bin" for m, kinds in answers.items() for k in kinds):
        st.button("Added to my pile ✓" if case["saved"] else "Add these to my pile",
                  type="primary", disabled=case["saved"], on_click=save, width="stretch",
                  key=f"save_mixed_{case['number']}")
