# Stayless photo model, GPU stage 1: which image backbone predicts photo appeal best,
# and what does a browser-sized one give up? Frozen embeddings + simple heads, same folds as the CPU notebook.
import os, glob, time, json, subprocess, sys
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, roc_auc_score

SEED = 42
OUT = "/kaggle/working"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")

def find(pattern):
    for depth in ("*/", "*/*/", "*/*/*/", ""):
        hits = sorted(glob.glob(f"/kaggle/input/{depth}{pattern}"))
        if hits:
            return hits[0]
    raise FileNotFoundError(pattern)

PAW_CSV = find("petfinder-pawpularity-score/train.csv"); PAW_DIR = os.path.dirname(PAW_CSV)
paw = pd.read_csv(PAW_CSV)
paths = [f"{PAW_DIR}/train/{i}.jpg" for i in paw.Id]
yP = paw.Pawpularity.values.astype(float)
pfolds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(paths, pd.qcut(yP, 10, labels=False, duplicates="drop")))
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))

import timm
print("timm", timm.__version__)

class DS(torch.utils.data.Dataset):
    def __init__(self, paths, tf): self.p, self.tf = paths, tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert("RGB"))

@torch.no_grad()
def embed(name, size=224, kw=None):
    m = timm.create_model(name, pretrained=True, num_classes=0, **(kw or {})).eval().to(DEV)
    cfg = timm.data.resolve_data_config({}, model=m); cfg["input_size"] = (3, size, size); cfg["crop_pct"] = 1.0
    tf = timm.data.create_transform(**cfg)
    dl = torch.utils.data.DataLoader(DS(paths, tf), batch_size=64, num_workers=4)
    outs = []
    with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
        for xb in dl:
            outs.append(m(xb.to(DEV)).float().cpu().numpy())
    n_params = sum(p.numel() for p in m.parameters())
    del m; torch.cuda.empty_cache()
    return np.concatenate(outs), n_params, cfg

def evaluate(E):
    o_r, o_s = np.zeros(len(yP)), np.zeros(len(yP))
    for tr, va in pfolds:
        sc = StandardScaler().fit(E[tr]); a, b = sc.transform(E[tr]), sc.transform(E[va])
        o_r[va] = Ridge(alpha=E.shape[1] * 2.0).fit(a, yP[tr]).predict(b)
        o_s[va] = SVR(C=16.0).fit(a, yP[tr]).predict(b)
    sp = lambda p: pd.Series(p).corr(pd.Series(yP), method="spearman")
    return dict(ridge_rmse=rmse(yP, o_r), svr_rmse=rmse(yP, o_s), svr_spearman=sp(o_s)), o_s

CANDIDATES = [  # (timm name, input size, kwargs); small ones are browser candidates
    ("mobilenetv3_large_100.ra_in1k", 224, None),
    ("efficientnet_b0.ra_in1k", 224, None),
    ("convnext_atto.d2_in1k", 224, None),
    ("vit_small_patch14_dinov2.lvd142m", 224, {"img_size": 224}),
    ("fastvit_mci0.apple_mclip", 256, None),
    ("vit_base_patch16_clip_224.openai", 224, None),
    ("vit_large_patch14_clip_224.openai", 224, None),
]
rows, EMB = [], {}
os.makedirs(f"{OUT}/emb", exist_ok=True)
for name, size, kw in CANDIDATES:
    t = time.time()
    try:
        E, n, cfg = embed(name, size, kw)
    except Exception as ex:
        print("SKIP", name, repr(ex)[:200]); continue
    np.save(f"{OUT}/emb/{name}.npy", E.astype(np.float16)); EMB[name] = E
    res, _ = evaluate(E)
    rows.append(dict(backbone=name, params_M=round(n / 1e6, 1), dim=E.shape[1], **{k: round(v, 3) for k, v in res.items()},
                     secs=round(time.time() - t)))
    print(rows[-1], flush=True)
bench = pd.DataFrame(rows)
bench.loc[len(bench)] = dict(backbone="mean baseline", params_M=0, dim=0, ridge_rmse=round(rmse(yP, np.full(len(yP), yP.mean())), 3))
print(bench.to_string(index=False))
bench.to_csv(f"{OUT}/backbone_bench.csv", index=False)
