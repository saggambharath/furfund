"""Build the single-file web app: inject the trained models into the page template.
Usage: python build.py models/stayless_models.json  ->  writes index.html"""
import json, sys, os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "app", "index.src.html")).read()
M = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "models", "stayless_models.json")))
p2 = os.path.join(here, "models", "stayless_photo_coach.json")
if os.path.exists(p2):  # full photo model (ONNX, runs in the browser); the page falls back to the quick model without it
    M["photo2"] = json.load(open(p2))
    M["photo2"]["model_mb"] = round(os.path.getsize(os.path.join(here, "models", M["photo2"]["model_file"])) / 1e6)
    M["photo2"].pop("backbone_bench", None)
js = json.dumps(M, separators=(",", ":")).replace("</", "<\\/")
assert "/*MODELS_JSON*/" in src
open(os.path.join(here, "index.html"), "w").write(src.replace("/*MODELS_JSON*/", js))
print("built index.html")
