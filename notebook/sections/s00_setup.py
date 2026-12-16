# Stayless: data science behind an AI fundraising system for shelters and rescuers
# PetFinder.my "AI Fur Good" hackathon. Runs offline on CPU in about 10 minutes.
# Outputs: /kaggle/working/stayless_models.json (all models the live app runs in the browser)
import os, glob, json, math, time, re, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
SEED = 42
rng = np.random.default_rng(SEED)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."

def find(pattern):
    for depth in ("*/", "*/*/", "*/*/*/", ""):
        hits = sorted(glob.glob(f"/kaggle/input/{depth}{pattern}"))
        if hits:
            return hits[0]
    raise FileNotFoundError(pattern)

ADOPT_CSV = find("petfinder-adoption-prediction/train/train.csv")
ADOPT_DIR = os.path.dirname(os.path.dirname(ADOPT_CSV))
PAW_CSV = find("petfinder-pawpularity-score/train.csv")
PAW_DIR = os.path.dirname(PAW_CSV)
print("adoption data:", ADOPT_DIR)
print("pawpularity data:", PAW_DIR)
t0 = time.time()
