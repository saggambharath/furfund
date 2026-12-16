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
# 3) ABUSE SAFEGUARD: sponsors pay per verified engagement ("RM1 per 100 real cheers"),
# so fake engagement must be filtered. No public labelled data exists for this product, so we
# simulate documented session logs and, importantly, hold out a smarter bot type at test time.
def simulate_sessions(n, kind, rng):
    rows = []
    for _ in range(n):
        if kind == "human":
            ev = int(rng.lognormal(2.0, 0.7)) + 1
            gaps = rng.lognormal(1.6, 0.9, ev)            # seconds; bursty, heavy-tailed
            moves = rng.poisson(rng.uniform(4, 25), ev).sum()
            scroll = rng.beta(2.5, 1.5); distinct = rng.uniform(0.3, 1.0)
            dwell = rng.lognormal(1.8, 0.6)
        elif kind == "naive_bot":
            ev = int(rng.integers(30, 400))
            gaps = np.full(ev, rng.uniform(0.2, 2.0)) + rng.normal(0, 0.01, ev)
            moves = 0; scroll = rng.uniform(0, 0.05); distinct = rng.uniform(0.0, 0.2); dwell = rng.uniform(0.1, 0.6)
        elif kind == "jitter_bot":
            ev = int(rng.integers(20, 200))
            gaps = rng.uniform(0.5, 4.0, ev)
            moves = rng.poisson(1, ev).sum(); scroll = rng.uniform(0, 0.3); distinct = rng.uniform(0.1, 0.6); dwell = rng.uniform(0.5, 2.0)
        else:  # mimic_bot: NOT seen in training. Human-like timing, but scripted pointer and scroll.
            ev = int(rng.lognormal(2.6, 0.5)) + 1
            gaps = rng.lognormal(1.2, 0.5, ev)
            moves = rng.poisson(3, ev).sum(); scroll = rng.uniform(0.2, 0.6); distinct = rng.uniform(0.6, 1.0); dwell = rng.lognormal(1.0, 0.3)
        gaps = np.clip(gaps, 0.05, 600)
        dur = gaps.sum()
        rows.append({"log_events": math.log1p(ev), "events_per_min": ev / max(dur / 60, 1e-3),
                     "gap_cv": gaps.std() / gaps.mean(), "log_min_gap": math.log10(gaps.min()),
                     "moves_per_event": moves / ev, "scroll_depth": scroll, "distinct_ratio": distinct,
                     "log_dwell": math.log10(dwell), "kind": kind})
    return pd.DataFrame(rows)

BOT_FEATURES = ["log_events", "events_per_min", "gap_cv", "log_min_gap", "moves_per_event", "scroll_depth", "distinct_ratio", "log_dwell"]
r = np.random.default_rng(7)
train_s = pd.concat([simulate_sessions(6000, "human", r), simulate_sessions(1500, "naive_bot", r), simulate_sessions(1500, "jitter_bot", r)])
test_s = pd.concat([simulate_sessions(3000, "human", r), simulate_sessions(500, "naive_bot", r),
                    simulate_sessions(500, "jitter_bot", r), simulate_sessions(1000, "mimic_bot", r)])
ytr = (train_s.kind != "human").astype(int).values
bot_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(train_s[BOT_FEATURES], ytr)
p_tr_h = bot_lr.predict_proba(train_s.loc[train_s.kind == "human", BOT_FEATURES])[:, 1]
BOT_THRESHOLD = float(np.quantile(p_tr_h, 0.99))  # block at most ~1% of real people
pt = bot_lr.predict_proba(test_s[BOT_FEATURES])[:, 1]
bot_report = test_s.assign(flagged=pt >= BOT_THRESHOLD).groupby("kind").flagged.mean().rename("share flagged").round(3)
print("Held-out sessions, threshold set for <=1% false blocks on humans:"); print(bot_report.to_string())
print("mimic_bot was never seen in training: its catch rate is the honest estimate for new attackers."
      " Server-side caps (max cheers per device per day, payout only after 48h review) cover the rest.")
sc, lrm = bot_lr.named_steps["standardscaler"], bot_lr.named_steps["logisticregression"]
bot_export = {"features": BOT_FEATURES, "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(),
              "coef": lrm.coef_[0].round(6).tolist(), "intercept": round(float(lrm.intercept_[0]), 6),
              "threshold": round(BOT_THRESHOLD, 6), "heldout": bot_report.to_dict()}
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
