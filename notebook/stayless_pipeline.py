# Stayless: data science behind an AI fundraising system for shelters and rescuers
# PetFinder.my "AI Fur Good" hackathon. Runs offline on CPU in a few minutes.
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


# Helpers: compact LightGBM export that the browser evaluates with ~20 lines of JavaScript.
# Each tree is stored as flat arrays: f (feature index, -1 = leaf), t (threshold),
# l / r (child indices), v (leaf value). Rule: go left when x <= t (no NaNs reach the model).
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, mean_squared_error

def export_lgb(booster, feature_names, digits=6):
    trees = []
    for ti in booster.dump_model()["tree_info"]:
        f, t, l, r, v = [], [], [], [], []
        def walk(node):
            i = len(f)
            f.append(-1); t.append(0.0); l.append(-1); r.append(-1); v.append(0.0)
            if "split_feature" not in node:
                v[i] = round(float(node["leaf_value"]), digits)
                return i
            assert node["decision_type"] == "<=", node["decision_type"]
            f[i] = int(node["split_feature"]); t[i] = float(node["threshold"])
            l[i] = walk(node["left_child"]); r[i] = walk(node["right_child"])
            return i
        walk(ti["tree_structure"])
        trees.append({"f": f, "t": t, "l": l, "r": r, "v": v})
    return {"features": list(feature_names), "trees": trees}

def eval_export(model, X):
    """Pure-Python twin of the app's JavaScript evaluator, used to prove parity."""
    X = np.asarray(X, dtype=np.float64)
    out = np.zeros(len(X))
    for tr in model["trees"]:
        f, t, l, r, v = tr["f"], tr["t"], tr["l"], tr["r"], tr["v"]
        for k in range(len(X)):
            i = 0
            while f[i] >= 0:
                i = l[i] if X[k, f[i]] <= t[i] else r[i]
            out[k] += v[i]
    return out

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def calib_table(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    return pd.DataFrame({"pred": p, "obs": y}).groupby(q, observed=True).mean().round(3)


# 1) WHO NEEDS FUNDING MOST: predicting long-stay pets (not adopted within 100 days)
# A long stay costs the rescuer months of food and vet bills, so these pets get priority
# in Stayless's sponsor campaigns. Only fields a rescuer types into a listing form are used,
# so the same model runs on brand-new pets in the browser.
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ad = pd.read_csv(ADOPT_CSV)
breeds = pd.read_csv(os.path.join(ADOPT_DIR, "breed_labels.csv"))
print(ad.shape, "long-stay rate:", round((ad.AdoptionSpeed == 4).mean(), 3))
print(ad.AdoptionSpeed.value_counts().sort_index().rename("pets per AdoptionSpeed class").to_dict())

breed_share = (ad.groupby(["Type", "Breed1"]).size() / ad.groupby("Type").size()).rename("share")
def adoption_features(df):
    d = pd.DataFrame(index=df.index)
    d["is_cat"] = (df.Type == 2).astype(int)
    d["age_months"] = df.Age.clip(0, 120)
    d["is_mixed"] = ((df.Breed1 == 307) | ((df.Breed2 > 0) & (df.Breed2 != df.Breed1))).astype(int)
    d["breed_share"] = [breed_share.get((a, b), 0.0) for a, b in zip(df.Type, df.Breed1)]
    d["gender"] = df.Gender
    d["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(1)
    d["color1"] = df.Color1
    d["maturity_size"] = df.MaturitySize
    d["fur_length"] = df.FurLength
    d["vaccinated"] = df.Vaccinated
    d["dewormed"] = df.Dewormed
    d["sterilized"] = df.Sterilized
    d["health"] = df.Health
    d["quantity"] = df.Quantity.clip(1, 20)
    d["fee"] = df.Fee.clip(0, 3000)
    d["photos"] = df.PhotoAmt.clip(0, 30)
    d["videos"] = df.VideoAmt.clip(0, 8)
    desc = df.Description.fillna("").astype(str)
    d["desc_chars"] = desc.str.len().clip(0, 6000)
    d["desc_words"] = desc.str.split().str.len().fillna(0).clip(0, 1000)
    name = df.Name.fillna("").astype(str).str.lower()
    d["has_name"] = (~name.str.contains(r"^\s*$|no name|unnamed|not named|nameless")).astype(int)
    return d.astype(float)

XA = adoption_features(ad); yA = (ad.AdoptionSpeed == 4).astype(int).values
groups = ad.RescuerID.values  # same rescuer never appears in both train and validation
folds = list(GroupKFold(n_splits=5).split(XA, yA, groups))

A_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_child_samples=40,
                feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                verbose=-1, seed=SEED)
oof = {"base rate": np.zeros(len(yA)), "logistic regression": np.zeros(len(yA)), "LightGBM": np.zeros(len(yA))}
best_iters = []
for tr, va in folds:
    oof["base rate"][va] = yA[tr].mean()
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    lr.fit(XA.iloc[tr], yA[tr]); oof["logistic regression"][va] = lr.predict_proba(XA.iloc[va])[:, 1]
    m = lgb.train(A_PARAMS, lgb.Dataset(XA.iloc[tr], yA[tr]), 2000,
                  valid_sets=[lgb.Dataset(XA.iloc[va], yA[va])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    best_iters.append(m.best_iteration); oof["LightGBM"][va] = m.predict(XA.iloc[va], num_iteration=m.best_iteration)

rows = []
for k, p in oof.items():
    rows.append({"model": k, "ROC AUC": roc_auc_score(yA, p) if p.std() > 0 else 0.5,
                 "log loss": log_loss(yA, p), "Brier": brier_score_loss(yA, p)})
adopt_scores = pd.DataFrame(rows).round(4)
print("5-fold GroupKFold (by rescuer) out-of-fold results:"); print(adopt_scores.to_string(index=False))

pA = oof["LightGBM"]
print("\nCalibration (deciles of predicted risk):"); print(calib_table(yA, pA).to_string())
print("\nTop-decile precision: share of truly long-stay pets among the 10% the model ranks riskiest:",
      round(yA[pA >= np.quantile(pA, 0.9)].mean(), 3), "vs base rate", round(yA.mean(), 3))

# Error analysis: where is the model weak?
ea = pd.DataFrame({"y": yA, "p": pA, "type": np.where(XA.is_cat == 1, "cat", "dog"),
                   "age": pd.cut(XA.age_months, [-1, 3, 12, 36, 200], labels=["0-3m", "4-12m", "1-3y", "3y+"]),
                   "photos": pd.cut(XA.photos, [-1, 0, 2, 5, 100], labels=["0", "1-2", "3-5", "6+"])})
for col in ["type", "age", "photos"]:
    g = ea.groupby(col, observed=True).apply(lambda s: pd.Series({"n": len(s), "long_stay_rate": s.y.mean(),
                                                                  "AUC": roc_auc_score(s.y, s.p) if s.y.nunique() > 1 else np.nan}))
    print(f"\nBy {col}:"); print(g.round(3).to_string())

A_ITERS = int(np.mean(best_iters))
adopt_model = lgb.train(A_PARAMS, lgb.Dataset(XA, yA), A_ITERS)
imp = pd.Series(adopt_model.feature_importance("gain"), XA.columns).sort_values(ascending=False)
print("\nFeature importance (gain share):"); print((imp / imp.sum()).round(3).head(12).to_string())

# What a rescuer can change today: model-estimated risk if a listing adds photos and a longer story.
# These are associations learned from historical listings, not causal effects; the app words them as tips.
low = XA[(XA.photos <= 1) & (XA.desc_words < 30)]
what_if = XA.loc[low.index].copy(); what_if["photos"] = 5; what_if["desc_words"] = 80; what_if["desc_chars"] = 450
delta = adopt_model.predict(what_if) - adopt_model.predict(low)
print(f"\nListings with <=1 photo and <30 words: {len(low)}; mean modelled change in long-stay risk "
      f"after 5 photos + 80-word story: {delta.mean():+.3f}")
adopt_export = export_lgb(adopt_model.booster_ if hasattr(adopt_model, "booster_") else adopt_model, XA.columns)
parity = np.abs(sigmoid(eval_export(adopt_export, XA.values[:500])) - adopt_model.predict(XA.iloc[:500])).max()
print("export parity max abs diff:", parity); assert parity < 1e-5


# 2) PHOTO COACH: 14 image-quality features that the browser computes with identical math
# (canvas pixels -> same formulas in JavaScript), so no image ever leaves the user's phone
# and inference costs nothing.
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

PHOTO_FEATURES = ["brightness", "contrast", "dark_frac", "bright_frac", "saturation", "colorfulness",
                  "sharpness_log", "center_focus", "edge_density", "entropy", "center_bright_diff",
                  "aspect", "min_side_log", "warmth"]

def photo_features_from_rgb(a, orig_w, orig_h):
    """a: HxWx3 float array in [0,1] (image resized so the long side is 256 px)."""
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    g = 0.299 * R + 0.587 * G + 0.114 * B
    mx, mn = a.max(-1), a.min(-1)
    sat = (mx - mn) / (mx + 1e-6)
    rg, yb = R - G, 0.5 * (R + G) - B
    lap = (g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1])
    h, w = lap.shape
    cy0, cy1, cx0, cx1 = h // 4, h - h // 4, w // 4, w - w // 4
    center = lap[cy0:cy1, cx0:cx1]
    gc = g[1:-1, 1:-1]
    border_mask = np.ones_like(gc, bool); border_mask[cy0:cy1, cx0:cx1] = False
    hist = np.histogram(g, bins=32, range=(0, 1))[0] / g.size
    ent = -(hist[hist > 0] * np.log2(hist[hist > 0])).sum()
    var_all = lap.var() + 1e-8
    return [g.mean(), g.std(), (g < 0.08).mean(), (g > 0.92).mean(), sat.mean(),
            math.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * math.sqrt(rg.mean() ** 2 + yb.mean() ** 2),
            math.log10(var_all), center.var() / var_all, (np.abs(lap) > 0.1).mean(), ent,
            gc[~border_mask].mean() - gc[border_mask].mean(),
            orig_w / orig_h, math.log10(min(orig_w, orig_h)), (R - B).mean()]

def load_small(path, resample=Image.BILINEAR):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 256 / max(w, h)
    small = im.resize((max(8, round(w * s)), max(8, round(h * s))), resample)
    return np.asarray(small, dtype=np.float64) / 255.0, w, h

def feats_for(path):
    a, w, h = load_small(path)
    return photo_features_from_rgb(a, w, h)

paw = pd.read_csv(PAW_CSV)
paths = [os.path.join(PAW_DIR, "train", f"{i}.jpg") for i in paw.Id]
t1 = time.time()
with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
    XP = pd.DataFrame(list(ex.map(feats_for, paths, chunksize=64)), columns=PHOTO_FEATURES)
print(f"photo features for {len(XP)} images in {time.time() - t1:.0f}s")
print(XP.describe().T[["mean", "std", "min", "max"]].round(3).to_string())


# Photo models: (a) Pawpularity regression (photo appeal, from page-view statistics),
# (b) classifiers for the human-labelled photo problems the coach explains (blur, too far, etc.).
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import Ridge

yP = paw.Pawpularity.values.astype(float)
pfolds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(XP, pd.qcut(yP, 10, labels=False, duplicates="drop")))
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
P_PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_child_samples=60,
                feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=SEED)
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
oofP = {k: np.zeros(len(yP)) for k in ["mean baseline", "ridge (photo features)", "LightGBM (photo features)",
                                       "LightGBM (12 human-labelled flags)"]}
p_iters = []
for tr, va in pfolds:
    oofP["mean baseline"][va] = yP[tr].mean()
    rd = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(XP.iloc[tr], yP[tr]); oofP["ridge (photo features)"][va] = rd.predict(XP.iloc[va])
    m = lgb.train(P_PARAMS, lgb.Dataset(XP.iloc[tr], yP[tr]), 3000, valid_sets=[lgb.Dataset(XP.iloc[va], yP[va])],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    p_iters.append(m.best_iteration); oofP["LightGBM (photo features)"][va] = m.predict(XP.iloc[va], num_iteration=m.best_iteration)
    mf = lgb.train(P_PARAMS, lgb.Dataset(paw[FLAGS].iloc[tr], yP[tr]), 300)
    oofP["LightGBM (12 human-labelled flags)"][va] = mf.predict(paw[FLAGS].iloc[va])
paw_scores = pd.DataFrame([{"model": k, "RMSE": rmse(yP, p), "Spearman": pd.Series(p).corr(pd.Series(yP), method="spearman") if np.std(p) > 0 else 0}
                           for k, p in oofP.items()]).round(3)
print("Pawpularity, 5-fold out-of-fold:"); print(paw_scores.to_string(index=False))
print("Honest reading: photo appeal is a noisy target (page views depend on much more than the photo);"
      " the features rank photos better than chance but explain only a small share of variance.")
pP = oofP["LightGBM (photo features)"]
top, bot = yP[pP >= np.quantile(pP, 0.8)].mean(), yP[pP <= np.quantile(pP, 0.2)].mean()
print(f"Mean real Pawpularity of photos the model ranks top-20%: {top:.1f} vs bottom-20%: {bot:.1f}")

P_ITERS = int(np.mean(p_iters))
paw_model = lgb.train(P_PARAMS, lgb.Dataset(XP, yP), P_ITERS)
paw_export = export_lgb(paw_model, PHOTO_FEATURES)
assert np.abs(eval_export(paw_export, XP.values[:300]) - paw_model.predict(XP.iloc[:300])).max() < 1e-4

# Photo-problem classifiers: only those that clear AUC 0.70 out-of-fold are used for coaching tips.
F_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=7, min_child_samples=60, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=SEED)
flag_rows, flag_exports = [], {}
for fl in FLAGS:
    y = paw[fl].values
    if y.mean() < 0.02 or y.mean() > 0.98:
        continue
    o = np.zeros(len(y))
    for tr, va in pfolds:
        mm = lgb.train(F_PARAMS, lgb.Dataset(XP.iloc[tr], y[tr]), 200); o[va] = mm.predict(XP.iloc[va])
    auc = roc_auc_score(y, o)
    flag_rows.append({"flag": fl, "prevalence": y.mean(), "OOF AUC": auc, "used by coach": auc >= 0.70})
    if auc >= 0.70:
        mm = lgb.train(F_PARAMS, lgb.Dataset(XP, y), 200)
        e = export_lgb(mm, PHOTO_FEATURES); e["auc"] = round(auc, 3); e["prevalence"] = round(float(y.mean()), 3)
        e["threshold"] = float(np.quantile(o[y == 0], 0.9))  # flag a problem when riskier than 90% of clean photos
        flag_exports[fl] = e
flag_table = pd.DataFrame(flag_rows).round(3)
print("\nPhoto-problem detectors:"); print(flag_table.to_string(index=False))

# Robustness: browsers resize images differently from PIL. Recompute features with two other
# resampling filters and check how much the app's outputs would move.
sample = paths[:300]
def feats_with(p, rs):
    a, w, h = load_small(p, rs); return photo_features_from_rgb(a, w, h)
base_pred = paw_model.predict(XP.iloc[:300])
for name, rs in [("bicubic", Image.BICUBIC), ("lanczos", Image.LANCZOS)]:
    Xa = pd.DataFrame([feats_with(p, rs) for p in sample], columns=PHOTO_FEATURES)
    print(f"resampling={name}: mean |change| in predicted Pawpularity = {np.abs(paw_model.predict(Xa) - base_pred).mean():.2f} points")
paw_pct = np.quantile(pP, np.linspace(0, 1, 101)).round(3).tolist()  # app shows "better than X% of photos"


# 3) ABUSE SAFEGUARD: sponsors pay per verified cheer, so fake engagement must be filtered.
# No public labelled logs exist for this product, so sessions are simulated from documented behaviour.
# v2: (a) per-cheer pointer evidence (path straightness, speed variation, where on the button the click lands,
# pause before the click), (b) phone and keyboard users modelled explicitly so they are not mistaken for bots,
# (c) three attacker types held out of training, plus a paid click farm, and (d) a sweep that makes the
# held-out bot steadily more human to show where the filter stops working.
MODES = ["mouse", "touch", "key"]

def _cheers(kind, rng):
    """One simulated visit: a list of cheers, each with what the browser can observe about it."""
    if kind.startswith("human"):
        mode = {"human_mouse": "mouse", "human_touch": "touch", "human_key": "key"}[kind]
        n = int(rng.lognormal(1.6, 0.6)) + 1
        gaps = rng.lognormal(1.6, 0.9, n); first = rng.lognormal(1.8, 0.7)
        scroll = rng.beta(2.5, 1.5); pets = rng.integers(1, 7, n)
        out = []
        for i in range(n):
            c = dict(mode=mode, gap=gaps[i])
            if mode == "mouse":
                c.update(moves=rng.poisson(rng.uniform(6, 30)), straight=rng.beta(7, 2.2), speed_cv=rng.lognormal(-0.2, 0.35),
                         offset=abs(rng.normal(0.22, 0.12)), pause=rng.lognormal(np.log(0.22), 0.5))
            elif mode == "touch":
                c.update(moves=rng.poisson(2), straight=np.nan, speed_cv=np.nan, offset=abs(rng.normal(0.30, 0.15)), pause=np.nan)
            else:
                c.update(moves=0, straight=np.nan, speed_cv=np.nan, offset=np.nan, pause=np.nan)
            out.append(c)
        return out, first, scroll, pets
    if kind == "click_farm":  # real people paid to cheer: human hands, abnormal volume on few pets
        n = int(rng.integers(40, 160)); gaps = rng.lognormal(0.6, 0.5, n)
        out = [dict(mode="touch", gap=g, moves=rng.poisson(1), straight=np.nan, speed_cv=np.nan, offset=abs(rng.normal(0.28, 0.14)), pause=np.nan) for g in gaps]
        return out, rng.lognormal(1.0, 0.5), rng.uniform(0.0, 0.3), rng.integers(1, 3, n)
    if kind == "spread_farm":  # the same farm, spread thin: a few cheers per visit from many phones
        n = int(rng.integers(3, 10)); gaps = rng.lognormal(1.4, 0.7, n)
        out = [dict(mode="touch", gap=g, moves=rng.poisson(2), straight=np.nan, speed_cv=np.nan, offset=abs(rng.normal(0.30, 0.15)), pause=np.nan) for g in gaps]
        return out, rng.lognormal(1.6, 0.7), rng.beta(2.5, 1.5), rng.integers(1, 7, n)
    if kind == "naive_bot":
        n = int(rng.integers(30, 400)); g = rng.uniform(0.2, 2.0)
        out = [dict(mode="mouse", gap=g + rng.normal(0, 0.01), moves=0, straight=1.0, speed_cv=0.0, offset=0.0, pause=0.0) for _ in range(n)]
        return out, rng.uniform(0.1, 0.6), rng.uniform(0, 0.05), rng.integers(1, 2, n)
    if kind == "jitter_bot":
        n = int(rng.integers(20, 200))
        out = [dict(mode="mouse", gap=rng.uniform(0.5, 4.0), moves=rng.poisson(1), straight=1.0, speed_cv=0.0,
                    offset=rng.uniform(0, 0.05), pause=rng.uniform(0.0, 0.05)) for _ in range(n)]
        return out, rng.uniform(0.2, 3), rng.uniform(0, 0.3), rng.integers(1, 4, n)
    if kind == "scripted_pointer_bot":  # moves the mouse in straight, even-speed lines to the button centre
        n = int(rng.integers(10, 120))
        out = [dict(mode="mouse", gap=rng.lognormal(0.9, 0.3), moves=int(rng.integers(5, 15)), straight=rng.uniform(0.97, 1.0),
                    speed_cv=rng.uniform(0.0, 0.1), offset=rng.uniform(0.0, 0.06), pause=rng.uniform(0.0, 0.08)) for _ in range(n)]
        return out, rng.uniform(0.5, 3), rng.uniform(0.1, 0.5), rng.integers(1, 7, n)
    # ---- held out of training ----
    if kind == "mimic_bot":  # curved paths, random click spots, human-like timing
        n = int(rng.lognormal(2.6, 0.5)) + 1
        out = [dict(mode="mouse", gap=rng.lognormal(1.2, 0.5), moves=rng.poisson(10), straight=rng.beta(25, 2), speed_cv=rng.uniform(0.15, 0.5),
                    offset=rng.uniform(0.03, 0.18), pause=rng.uniform(0.05, 0.2)) for _ in range(n)]
        return out, rng.lognormal(1.2, 0.4), rng.uniform(0.2, 0.6), rng.integers(1, 7, n)
    if kind == "ai_agent":  # an LLM computer-use agent: slow, screenshot-paced, jumps straight to element centres
        n = int(rng.integers(8, 60))
        out = [dict(mode="mouse", gap=rng.uniform(2.5, 9.0), moves=int(rng.integers(0, 2)), straight=1.0, speed_cv=0.0,
                    offset=rng.uniform(0.0, 0.04), pause=rng.uniform(0.3, 1.2)) for _ in range(n)]
        return out, rng.uniform(3, 12), rng.uniform(0.3, 0.9), rng.integers(1, 7, n)
    if kind == "touch_spoof_bot":  # automation that fires touch events, so there is no pointer path to inspect
        n = int(rng.integers(20, 150)); g = rng.uniform(0.6, 2.5)
        out = [dict(mode="touch", gap=g * rng.uniform(0.9, 1.1), moves=0, straight=np.nan, speed_cv=np.nan, offset=rng.uniform(0.0, 0.08), pause=np.nan) for _ in range(n)]
        return out, rng.uniform(0.3, 2), rng.uniform(0, 0.2), rng.integers(1, 7, n)
    raise ValueError(kind)

# Neutral values used when a visit gives no evidence of a kind (no mouse cheers, or keyboard only).
NEUTRAL = {"straight": 0.78, "speed_cv": 0.85, "offset": 0.25, "log_pause": -0.65}

def visit_features(cheers, first, scroll, pets):
    """Must match sessionFeatures() in the app exactly (see tests/test_bot_parity.mjs)."""
    n = len(cheers); gaps = np.clip([first] + [c["gap"] for c in cheers[1:]], 0.05, 600)
    dur = gaps.sum(); m = gaps.mean()
    mouse = [c for c in cheers if c["mode"] == "mouse"]; aimed = [c for c in cheers if c["mode"] != "key"]
    traced = [c for c in mouse if min(c["moves"], 40) >= 3]   # a pointer path needs at least 3 samples to describe
    mean = lambda xs, k: float(np.mean(xs)) if len(xs) else NEUTRAL[k]
    return {
        "log_events": np.log1p(n), "events_per_min": n / max(dur / 60, 1e-3), "gap_cv": gaps.std() / m,
        "log_min_gap": np.log10(gaps.min()), "scroll_depth": min(1.0, scroll), "distinct_ratio": len(set(pets)) / n,
        "log_first_delay": np.log10(max(0.05, gaps[0])),
        "mouse_share": len(mouse) / n, "touch_share": sum(c["mode"] == "touch" for c in cheers) / n,
        "moves_per_mouse_cheer": float(np.mean([min(c["moves"], 40) for c in mouse])) if mouse else 0.0,
        "straightness": mean([c["straight"] for c in traced], "straight"),
        "speed_cv": mean([c["speed_cv"] for c in traced], "speed_cv"),
        "click_offset": mean([c["offset"] for c in aimed], "offset"),
        "log_pause": mean([np.log10(max(0.01, c["pause"])) for c in traced], "log_pause"),
    }

BOT_FEATURES = ["log_events", "events_per_min", "gap_cv", "log_min_gap", "scroll_depth", "distinct_ratio", "log_first_delay",
                "mouse_share", "touch_share", "moves_per_mouse_cheer", "straightness", "speed_cv", "click_offset", "log_pause"]

def simulate(spec, rng):
    rows = []
    for kind, n in spec:
        for _ in range(n):
            f = visit_features(*_cheers(kind, rng)); f["kind"] = kind; rows.append(f)
    return pd.DataFrame(rows)

HUMANS = [("human_mouse", 3500), ("human_touch", 5000), ("human_key", 500)]   # most PetFinder visitors are on phones
r = np.random.default_rng(7)
train_s = simulate(HUMANS + [("naive_bot", 1200), ("jitter_bot", 1200), ("scripted_pointer_bot", 1200)], r)
test_s = simulate([(k, n // 2) for k, n in HUMANS] + [("naive_bot", 400), ("jitter_bot", 400), ("scripted_pointer_bot", 400),
                  ("mimic_bot", 800), ("ai_agent", 800), ("touch_spoof_bot", 800), ("click_farm", 800), ("spread_farm", 800)], r)
is_bot = lambda d: (~d.kind.str.startswith("human")).astype(int).values
ytr = is_bot(train_s)

# Logistic model (what ships: 14 weights, readable) vs gradient boosting, both judged on held-out attackers.
bot_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=1.0)).fit(train_s[BOT_FEATURES], ytr)
bot_gb = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=40, verbose=-1).fit(train_s[BOT_FEATURES], ytr)

def at_1pct(model):
    # threshold: block at most ~0.5% of the training people in EACH group (mouse, phone, keyboard), so no group pays for another
    return max(float(np.quantile(model.predict_proba(g[BOT_FEATURES])[:, 1], 0.995))
               for _, g in train_s[ytr == 0].groupby("kind"))

rows = []
for name, mdl in [("logistic", bot_lr), ("boosted trees", bot_gb)]:
    thr = at_1pct(mdl); pt = mdl.predict_proba(test_s[BOT_FEATURES])[:, 1]
    rep = test_s.assign(flagged=pt >= thr).groupby("kind").flagged.mean()
    rows.append(rep.rename(name))
bot_compare = pd.concat(rows, axis=1).round(3)
held_out = ["mimic_bot", "ai_agent", "touch_spoof_bot", "click_farm", "spread_farm"]
bot_compare["seen in training"] = ["no" if k in held_out else ("people" if k.startswith("human") else "yes") for k in bot_compare.index]
print("Share of held-out visits flagged (threshold set to block at most 0.5% of each group of people in training):"); print(bot_compare.to_string())

BOT_THRESHOLD = at_1pct(bot_lr)
pt_lr = bot_lr.predict_proba(test_s[BOT_FEATURES])[:, 1]
bot_report = test_s.assign(flagged=pt_lr >= BOT_THRESHOLD).groupby("kind").flagged.mean().round(3)

# Sweep: make the mimic bot more human step by step (0 = mimic bot, 1 = indistinguishable from a mouse user).
def blend_visit(a, rng):
    ch, first, scroll, pets = _cheers("mimic_bot", rng)
    for c in ch:
        hc = _cheers("human_mouse", rng)[0][0]
        for k in ("straight", "speed_cv", "offset", "pause", "moves", "gap"):
            c[k] = (1 - a) * c[k] + a * hc[k]
    return visit_features(ch, first, scroll, pets)
sweep = []
for a in np.linspace(0, 1, 6):
    X = pd.DataFrame([blend_visit(a, r) for _ in range(600)])
    sweep.append({"how human the bot is": round(a, 1), "caught": round(float((bot_lr.predict_proba(X[BOT_FEATURES])[:, 1] >= BOT_THRESHOLD).mean()), 3)})
bot_sweep = pd.DataFrame(sweep); print(bot_sweep.to_string(index=False))
print("Behaviour alone cannot stop a perfect human imitation or a click farm on real phones. Payouts therefore also need"
      " server-side rules: a cap per device per day, payment only after a 48-hour review window, and per-sponsor budget caps.")

sc, lrm = bot_lr.named_steps["standardscaler"], bot_lr.named_steps["logisticregression"]
bot_export = {"features": BOT_FEATURES, "neutral": NEUTRAL, "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(),
              "coef": lrm.coef_[0].round(6).tolist(), "intercept": round(float(lrm.intercept_[0]), 6),
              "threshold": round(BOT_THRESHOLD, 6), "heldout": bot_report.to_dict(),
              "compare": bot_compare.reset_index().rename(columns={"index": "kind"}).to_dict("records"), "sweep": bot_sweep.to_dict("records")}


# 4) UNIT ECONOMICS: funds raised vs running cost per 1,000 monthly active users (MAU).
# Every input is an explicit, adjustable assumption with a range (not a measured fact);
# Monte Carlo gives P10/P50/P90 so judges and shelters can see the downside case too.
ASSUMPTIONS = {  # (low, mode, high) for triangular sampling; money in USD
    "share_listers": (0.08, 0.15, 0.25),           # MAU who list or own a pet (photo coach users)
    "glowup_conversion": (0.02, 0.05, 0.10),       # listers who buy the pay-what-you-want Glow-Up Pack
    "glowup_avg_usd": (1.5, 3.0, 5.0),
    "donor_conversion": (0.005, 0.015, 0.03),      # pet lovers who sponsor a specific pet need in a month
    "donation_avg_usd": (3.0, 6.0, 12.0),          # micro-sponsorships (vaccine, a week of food)
    "verified_cheers_per_user": (2, 6, 15),        # bot-filtered engagements per user per month
    "sponsor_usd_per_1000_cheers": (2.0, 5.0, 10.0),  # brand sponsor pays per verified cheer
    "sponsor_fill_rate": (0.1, 0.4, 0.8),          # share of cheers with a paying sponsor attached
    "payment_fee_pct": (0.025, 0.03, 0.035), "payment_fee_fixed_usd": (0.05, 0.2, 0.3),
}
COSTS_PER_1000_MAU_USD = {  # client-side inference => no GPU or API bills
    "static hosting + CDN (free tiers, 4 sessions x 0.5 MB per user)": 0.0,
    "serverless checkout + bot scoring API (paid tier spread over 50k MAU)": 0.10,
    "database (paid tier spread over 50k MAU)": 0.50,
    "model inference (runs in the user's browser)": 0.0,
    "domain, email and monitoring": 0.20,
}
tri = lambda lo, mode, hi, n: r.triangular(lo, mode, hi, n)
N = 20000
s = {k: tri(*v, N) for k, v in ASSUMPTIONS.items()}
users = 1000
glow_n = users * s["share_listers"] * s["glowup_conversion"]
don_n = users * (1 - s["share_listers"]) * s["donor_conversion"]
gross = glow_n * s["glowup_avg_usd"] + don_n * s["donation_avg_usd"]
fees = gross * s["payment_fee_pct"] + (glow_n + don_n) * s["payment_fee_fixed_usd"]
sponsor = users * s["verified_cheers_per_user"] * s["sponsor_fill_rate"] * s["sponsor_usd_per_1000_cheers"] / 1000
net = gross - fees + sponsor
cost = sum(COSTS_PER_1000_MAU_USD.values())
econ = pd.DataFrame({"funds to shelters / month (USD)": np.percentile(net, [10, 50, 90]),
                     "running cost / month (USD)": [cost] * 3,
                     "funds per $1 of cost": np.percentile(net, [10, 50, 90]) / cost},
                    index=["P10", "P50", "P90"]).round(2)
print("Per 1,000 monthly active users:"); print(econ.to_string())
print("Revenue mix at P50 (USD):", {"glow-up": round(float(np.median(glow_n * s['glowup_avg_usd'])), 2),
      "sponsorships": round(float(np.median(don_n * s['donation_avg_usd'])), 2), "sponsor cheers": round(float(np.median(sponsor)), 2)})
econ_export = {"assumptions": ASSUMPTIONS, "costs": COSTS_PER_1000_MAU_USD, "table": econ.reset_index().to_dict("records")}


# 5) EXPORT: one small JSON file holds every model the app runs in the browser.
breed_table = (breeds.assign(share=[breed_share.get((t, b), 0.0) for t, b in zip(breeds.Type, breeds.BreedID)])
               .query("share > 0").sort_values("share", ascending=False))
bundle = {
    "version": 1, "created": time.strftime("%Y-%m-%d"),
    "adoption": {**adopt_export, "metrics": adopt_scores.to_dict("records"),
                 "risk_deciles": np.quantile(pA, np.linspace(0, 1, 11)).round(4).tolist(),
                 "base_rate": round(float(yA.mean()), 4)},
    "breeds": [[int(b), int(t), n, round(float(s_), 5)] for b, t, n, s_ in
               breed_table[["BreedID", "Type", "BreedName", "share"]].itertuples(index=False)],
    "photo": {**paw_export, "metrics": paw_scores.to_dict("records"), "percentiles": paw_pct},
    "photo_flags": flag_exports, "photo_flag_table": flag_table.to_dict("records"),
    "bot": bot_export, "economics": econ_export,
}
path = os.path.join(OUT, "stayless_models.json")
with open(path, "w") as fh:
    json.dump(bundle, fh, separators=(",", ":"))
print(f"wrote {path}: {os.path.getsize(path) / 1024:.0f} KB; total runtime {time.time() - t0:.0f}s")


# 6) Shrink the bundle: thresholds to 7 significant digits, then re-check every model against the originals.
def shrink(m):
    for tr in m["trees"]:
        tr["t"] = [float(f"{x:.7g}") for x in tr["t"]]
        tr["v"] = [float(f"{x:.6g}") for x in tr["v"]]
    return m
check = [("adoption", bundle["adoption"], XA.values[:3000], lambda X: adopt_model.predict(X, raw_score=True)),
         ("photo", bundle["photo"], XP.values[:3000], lambda X: paw_model.predict(X))]
for name, m, X, ref in check:
    shrink(m); print(name, "trees:", len(m["trees"]), "max |diff| vs original model:", np.abs(eval_export(m, X) - ref(X)).max())
for fl, m in bundle["photo_flags"].items():
    shrink(m); print("flag", fl, "trees:", len(m["trees"]))
for k, v in bundle.items():
    print(k, round(len(json.dumps(v, separators=(",", ":"))) / 1024), "KB")
with open(path, "w") as fh:
    json.dump(bundle, fh, separators=(",", ":"))
print(f"final {path}: {os.path.getsize(path) / 1024:.0f} KB")
print(adopt_scores.to_string(index=False)); print(paw_scores.to_string(index=False)); print(flag_table.to_string(index=False)); print(bot_report.to_string())
