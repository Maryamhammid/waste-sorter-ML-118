# Waste Sorter

Upload a photo of one item. The model names the material, and an agent tells you
whether to sell it, reuse it or bin it.

**Team:** (names of all three members and who did which part)

## The problem

(Member 1: 3 to 5 sentences. Who has this problem, and why is a photo alone not enough?)

## Data

| Dataset | Used for | Licence |
|---|---|---|
| [TrashNet](https://github.com/garythung/trashnet) ([download](https://huggingface.co/datasets/garythung/trashnet)) | Training, validation and testing | MIT |
| [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) | Extra testing only | CC BY 4.0 |

(Member 1: how many photos, how they were split, and why RealWaste is kept separate.)

## Baseline: SVM

(Member 1: what the SVM looks at, its scores, and your colour and texture experiment.)

## Main model: EfficientNet-B0

(Member 2: what was fine-tuned and why, and how the confidence threshold was chosen.)

## Results and error analysis

(Member 2: a table comparing both models on both datasets, the confusion matrix
picture, and the main reasons for mistakes.)

## How the app works

```mermaid
flowchart TD
    U[User uploads a photo] --> A[Agent: Gemini, or fixed steps if Gemini fails]
    A -->|tool 1| M[classify_photo: EfficientNet-B0]
    M --> C{Confident enough?}
    C -->|no| P[ask_user: request a better photo]
    C -->|yes| Q{Paper or cardboard?}
    Q -->|yes| K[ask_user: clean, greasy, wet or drink carton?]
    Q -->|no| R[look_up_rule: rules.json]
    K --> R
    R --> O[Sell, reuse or bin, and how to prepare it]
```

(Member 3: explain the diagram, the three tools, and what happens if Gemini fails.
Add screenshots and the sources you checked for `rules.json`.)

## Run it on your computer

You need Python 3.11 or newer.

```bash
git clone https://github.com/Maryamhammid/waste-sorter-ML-118.git
cd waste-sorter-ML-118
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open the address it prints, usually http://127.0.0.1:7860.

**Gemini key (optional).** Get a free key from
[Google AI Studio](https://aistudio.google.com/apikey), copy `.env.example` to `.env`
and paste the key there. Never commit `.env`. Without a key the app still works, using
fixed steps. On the free tier, Google may use the text to improve its products.

## Train it again

```bash
python -m src.data               # download TrashNet
python -m src.train_svm          # baseline
python -m src.train_cnn          # main model and confidence threshold
python -m src.data realwaste     # download the extra test photos
python -m src.evaluate           # RealWaste scores and mistakes
python -m pytest                 # check the code
```

## Folders

| Path | What is inside |
|---|---|
| `app.py` | The web page |
| `rules.json` | The sell, reuse or bin advice |
| `src/` | Data, training, evaluation and the agent |
| `models/` | The trained models |
| `results/` | Scores, confusion matrices and mistakes |
| `tests/` | Automatic checks |

## Limitations

(Member 3: write these with the team. Include one item per photo, items with no class,
not tested on waste from Pakistan, and the weaker score on RealWaste.)

## Help from AI

(All: say honestly what Claude did, for example that it wrote the first version of the
code, and what you changed, tested and wrote yourselves.)
