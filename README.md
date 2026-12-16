# Stayless

Stayless helps animal shelters and individual rescuers raise money online. It is an entry to the PetFinder.my **AI Fur Good** hackathon on Kaggle.

**Live demo:** https://saggambharath.github.io/stayless/ (payments are simulated; nothing is charged) · **Demo video:** https://youtu.be/aPA5RC2VpXI

## What it does

| Tool | Who uses it | How it raises money | Model behind it |
|---|---|---|---|
| Photo coach + Glow-Up Pack | Rescuers listing a pet | Free coaching; pay what you want (from RM5) for an adoption story and sponsor card | DINOv2-small + kernel-ridge/MLP heads in the browser (ONNX, onnxruntime-web): Pawpularity RMSE 17.59 vs 20.59 baseline; photo-problem detectors with AUC 0.84–0.99 |
| Listing check + sponsor board | Rescuers and pet lovers | Pets likely to wait 100+ days are shown first, each with one costed need to sponsor | LightGBM long-wait classifier (AUC 0.753, GroupKFold by rescuer) |
| Verified cheers | Visitors and brand sponsors | Brands pay per verified cheer | Logistic bot filter, tested on a held-out bot type |

Every model runs in the visitor's browser: a 580 KB bundle (`models/stayless_models.json`) plus a 33 MB photo model (`models/stayless_photo_coach.onnx`) fetched once and cached. There is no server-side inference and no paid API. If the photo model cannot load, the page uses the original 14-feature LightGBM photo model.

## Repository layout

- `index.html` is the built single-file app, served by GitHub Pages.
- `app/index.src.html` is the app template; `build.py` injects the models into it.
- `notebook/stayless.ipynb` is the Kaggle notebook (also as `notebook/sections/*.py` and `notebook/stayless_pipeline.py`). It trains every model and writes `stayless_models.json`.
- `notebook/stayless_photo_gpu.ipynb` (and `notebook/gpu/*.py`) is the GPU notebook: backbone benchmark, DINOv2-small heads, quantisation comparison, ONNX export and tip thresholds.
- `models/stayless_models.json` holds the trained models exported from the Kaggle run; `models/stayless_photo_coach.onnx` and `.json` are the browser photo model and its metadata.
- `tests/test_parity.py` checks that the JavaScript image features match the Python ones on identical pixels (difference below 1e-13).
- `tests/ui_flow_test.py` is a headless browser run through every screen.
- `tests/photo_coach_test.py` runs the full photo model in headless Chrome on real photos; `tests/photo_onnx_parity.mjs` checks onnxruntime-web against Kaggle's Python outputs (max difference 5e-5).
- `docs/writeup.md` is the hackathon writeup.

## Reproduce

1. On Kaggle, open the competition, attach its data and run `notebook/stayless.ipynb`. It runs on CPU in about 2–3 minutes and needs no internet.
2. Copy `/kaggle/working/stayless_models.json` to `models/`.
3. For the photo model, run `notebook/stayless_photo_gpu.ipynb` with a GPU (T4) and internet on (about an hour), and unzip `stayless_photo_v2.zip` into `models/`.
4. Run `python build.py`, then serve the folder (for example `python -m http.server`) and open `index.html`.

## Data

The models use the PetFinder.my Adoption Prediction and Pawpularity datasets under the competition's rules. Only trained model parameters are published here, not the data. Stayless never scrapes or queries the live PetFinder.my site, and the pets on the demo board are invented.

## Licence

Code: MIT. Written documentation: CC BY 4.0.
