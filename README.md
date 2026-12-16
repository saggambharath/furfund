# Stayless

Stayless helps animal shelters and individual rescuers raise money online. It is an entry to the PetFinder.my **AI Fur Good** hackathon on Kaggle.

**Live demo:** https://saggambharath.github.io/stayless/ (payments are simulated; nothing is charged) · **Demo video:** https://youtu.be/aPA5RC2VpXI

## What it does

| Tool | Who uses it | How it raises money | Model behind it |
|---|---|---|---|
| Photo coach + Glow-Up Pack | Rescuers listing a pet | Free coaching; pay what you want (from RM5) for an adoption story and sponsor card | 14 in-browser image features, LightGBM photo-problem detectors (blur, text, collage, occlusion…), Pawpularity ranking |
| Listing check + sponsor board | Rescuers and pet lovers | Pets likely to wait 100+ days are shown first, each with one costed need to sponsor | LightGBM long-wait classifier (AUC 0.753, GroupKFold by rescuer) |
| Verified cheers | Visitors and brand sponsors | Brands pay per verified cheer | Logistic bot filter, tested on a held-out bot type |

Every model runs in the visitor's browser from one JSON file (`models/stayless_models.json`). There is no server-side inference and no paid API.

## Repository layout

- `index.html` is the built single-file app, served by GitHub Pages.
- `app/index.src.html` is the app template; `build.py` injects the models into it.
- `notebook/stayless.ipynb` is the Kaggle notebook (also as `notebook/sections/*.py` and `notebook/stayless_pipeline.py`). It trains every model and writes `stayless_models.json`.
- `models/stayless_models.json` holds the trained models exported from the Kaggle run.
- `tests/test_parity.py` checks that the JavaScript image features match the Python ones on identical pixels (difference below 1e-13).
- `tests/ui_flow_test.py` is a headless browser run through every screen.
- `docs/writeup.md` is the hackathon writeup.

## Reproduce

1. On Kaggle, open the competition, attach its data and run `notebook/stayless.ipynb`. It runs on CPU in about 2–3 minutes and needs no internet.
2. Copy `/kaggle/working/stayless_models.json` to `models/`.
3. Run `python build.py`, then open `index.html`.

## Data

The models use the PetFinder.my Adoption Prediction and Pawpularity datasets under the competition's rules. Only trained model parameters are published here, not the data. Stayless never scrapes or queries the live PetFinder.my site, and the pets on the demo board are invented.

## Licence

Code: MIT. Written documentation: CC BY 4.0.
